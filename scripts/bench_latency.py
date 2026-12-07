#!/usr/bin/env python3
"""Warm-start per-query latency benchmark on the five representative collections (CPU ONNX FP32, 4 threads).

  python scripts/bench_latency.py corpus --corpus fiqa --part base
  python scripts/bench_latency.py corpus --corpus fiqa --part llm     # requires Ollama (qwen3.5:4b)
  python scripts/bench_latency.py summary

Benchmarks BM25, RM3, Bo1, BGE-QE, CRVE (in-memory CPU ONNX FP32, 4 threads, 0 GPU at query time),
POOL (Gate-2-only over full context store, CPU ONNX), and optionally LLM-Q2E on:
  fiqa (100 queries), quora (100), bright_biology (53), nq (100), hotpotqa (100).
Writes results under results/runs/latency/ (ignored by git).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CORPORA = ("fiqa", "quora", "bright_biology", "nq", "hotpotqa")
STAGES = ["gate1_ms", "encode_ms", "gate2_ms", "retrieval_ms"]
THREADS = 4
SAMPLE_N = 100
SEED = 42


def rss_gib() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024**2, 2)
    except OSError:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2)


def sample_queries(ds: str) -> list:
    from crve.pipeline import common as C

    q_ids = C.queries(ds)
    if len(q_ids) <= SAMPLE_N:
        return q_ids
    rng = np.random.default_rng(SEED)
    idx = sorted(rng.choice(len(q_ids), size=SAMPLE_N, replace=False).tolist())
    return [q_ids[i] for i in idx]


def timed(fn, items, reset=None):
    # Full untimed warm-up pass, then one-query-per-call timed pass.
    for x in items:
        if reset:
            reset()
        fn(x)
    out = []
    for x in items:
        if reset:
            reset()
        t0 = time.perf_counter()
        val = fn(x)
        out.append(((time.perf_counter() - t0) * 1000.0, val))
    return out


def stage_base(ds: str, out_dir: str, threads: int = THREADS) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)

    import torch
    from crve.pipeline import assets as B
    from crve.pipeline import common as C
    from crve.pipeline import gate1 as G1
    from crve.pipeline import inram as IG
    from evaluation.baselines.pyterrier_harness import PyTerrierBaselineHarness, sanitize_default_query
    from evaluation.baselines.pyterrier_qe import DEFAULT_QE_CONFIG, BGEVocabQERewriter, BGEVocabSidecarManager
    from evaluation.benchmark_loader import BenchmarkLoader

    C.pin_terrier()
    torch.set_num_threads(threads)
    q_ids = sample_queries(ds)
    qs, _ = BenchmarkLoader.load_queries(ds)
    by_id = {str(q.get("query_id", q.get("qid", ""))): q for q in qs}
    sel = [by_id[x] for x in q_ids]
    qtext = BenchmarkLoader.load_query_texts_only(ds)
    rows, load, mem = [], {}, {}

    t0 = time.perf_counter()
    g1_cfg = G1.g1_with_seed(42)
    pt = B.init_terrier(g1_cfg)
    idx, n_docs = B.open_index(pt, ds)
    load["terrier_index_s"] = round(time.perf_counter() - t0, 2)
    mem["after_index_gib"] = rss_gib()

    def frame(q):
        return pd.DataFrame([{"qid": str(q.get("query_id", q.get("qid", ""))), "query": sanitize_default_query(q["question"])}])

    def plain(name, fn, reset=None):
        res = timed(fn, sel, reset=reset)
        rows.extend({"dataset": ds, "qid": str(q.get("query_id", q.get("qid", ""))), "method": name, "total_ms": ms} for q, (ms, _) in zip(sel, res))
        print(ds, name, f"median {np.median([ms for ms, _ in res]):.1f} ms", flush=True)

    h = PyTerrierBaselineHarness(index_dict={"index_default": idx})
    for name, pipe in (("bm25", "BM25_Default"), ("bm25_rm3", "BM25_RM3_Terrier_Default"), ("bm25_bo1", "BM25_Bo1_Terrier_Default")):
        tr = h.build_pipeline(pipe, excluded_map=None)
        plain(name, lambda q, tr=tr: tr.transform(frame(q)))

    ret = pt.terrier.Retriever(idx, wmodel="BM25", num_results=1000, controls={"termpipelines": "NoOp"})

    def retrieve(qid, qterms, top5):
        toks = {}
        for x in qterms:
            toks[x] = toks.get(x, 0.0) + 1.0
        for x in top5:
            toks[x] = 0.20
        ret.transform(pd.DataFrame([{"qid": qid, "query_toks": toks}]))

    t0 = time.perf_counter()
    gate1 = IG.Gate1(ds, g1_cfg, pt, idx, n_docs)
    gate2 = IG.Gate2(ds)
    enc = IG.Encoder(threads=threads)
    load["inram_assets_s"] = round(time.perf_counter() - t0, 2)
    mem["after_inram_gib"] = rss_gib()
    sizes = {"gate1_arrays_mib": round(gate1.nbytes() / 2**20, 1), "gate2_arrays_mib": round(gate2.nbytes() / 2**20, 1)}

    def staged(name, select):
        def run(q):
            qid, st = str(q.get("query_id", q.get("qid", ""))), {}
            qterms, top5 = select(str(q.get("question", "")), qid, st)
            t = time.perf_counter()
            retrieve(qid, qterms, top5)
            st["retrieval_ms"] = (time.perf_counter() - t) * 1000.0
            return st

        res = timed(run, sel)
        rows.extend(
            {"dataset": ds, "qid": str(q.get("query_id", q.get("qid", ""))), "method": name, "total_ms": ms, **{k: e[k] for k in STAGES}}
            for q, (ms, e) in zip(sel, res)
        )
        print(ds, name, f"median {np.median([ms for ms, _ in res]):.1f} ms", flush=True)

    def select_crve(question, qid, st):
        t = time.perf_counter()
        qterms, cands = gate1(question)
        st["gate1_ms"] = (time.perf_counter() - t) * 1000.0
        t = time.perf_counter()
        v = enc(qtext[qid])
        st["encode_ms"] = (time.perf_counter() - t) * 1000.0
        t = time.perf_counter()
        top5 = gate2.rank(v, cands)
        st["gate2_ms"] = (time.perf_counter() - t) * 1000.0
        return qterms, top5

    def select_pool(question, qid, st):
        t = time.perf_counter()
        qterms, _ = gate1.an.analyze(question)
        st["gate1_ms"] = (time.perf_counter() - t) * 1000.0
        t = time.perf_counter()
        v = enc(qtext[qid])
        st["encode_ms"] = (time.perf_counter() - t) * 1000.0
        t = time.perf_counter()
        top5 = gate2.whole_store(v, set(qterms))
        st["gate2_ms"] = (time.perf_counter() - t) * 1000.0
        return qterms, top5

    staged("crve_inram", select_crve)
    staged("pool_inram", select_pool)
    del gate1, gate2, enc

    orig = pt.terrier.Retriever

    def retriever_noop(*args, **kwargs):
        controls = dict(kwargs.pop("controls", None) or {})
        controls["termpipelines"] = "NoOp"
        return orig(*args, controls=controls, **kwargs)

    pt.terrier.Retriever = retriever_noop
    t0 = time.perf_counter()
    mgr = BGEVocabSidecarManager(DEFAULT_QE_CONFIG["bge_vocab_qe"])
    h.bge_vocab_rewriter = BGEVocabQERewriter(mgr.build_or_load_sidecar(ds, idx), DEFAULT_QE_CONFIG["bge_vocab_qe"])
    load["bge_qe_s"] = round(time.perf_counter() - t0, 2)
    tr = h.build_pipeline("BGE_Vocab_QE", excluded_map=None)
    plain("bm25_bge_qe", lambda q: tr.transform(frame(q)), reset=h.bge_vocab_rewriter.surface_cache.clear)

    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_parquet(os.path.join(out_dir, f"latency_{ds}_base.parquet"), index=False)
    with open(os.path.join(out_dir, f"run_latency_{ds}_base.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"collection": ds, "queries": len(sel), "threads": threads, "load_seconds": load, "rss_gib": mem, "array_sizes": sizes},
            f,
            indent=2,
        )


def stage_llm(ds: str, out_dir: str) -> None:
    from crve.pipeline import assets as B
    from crve.pipeline import common as C
    from crve.pipeline import gate1 as G1
    from crve.pipeline import retrieval as R
    from evaluation.baselines.pyterrier_harness import PyTerrierBaselineHarness, sanitize_default_query
    from evaluation.baselines.pyterrier_qe import DEFAULT_QE_CONFIG, LLMQEKeywordRewriter
    from evaluation.benchmark_loader import BenchmarkLoader

    C.pin_terrier()
    q_ids = sample_queries(ds)
    qs, _ = BenchmarkLoader.load_queries(ds)
    by_id = {str(q.get("query_id", q.get("qid", ""))): q for q in qs}
    sel = [by_id[x] for x in q_ids]

    g1_cfg = G1.g1_with_seed(42)
    pt = B.init_terrier(g1_cfg)
    idx, _ = B.open_index(pt, ds)
    R.patch_path_f()
    h = PyTerrierBaselineHarness(index_dict={"index_default": idx})
    cfg = dict(DEFAULT_QE_CONFIG["llm_q2e_zs"], raw_cache_dir=os.path.join(out_dir, "llm_fresh_cache", ds))
    h.llm_q2e_rewriter = LLMQEKeywordRewriter(cfg)
    tr = h.build_pipeline("LLM_Q2E_ZS", excluded_map=None)

    def run(q):
        return tr.transform(pd.DataFrame([{"qid": str(q.get("query_id", q.get("qid", ""))), "query": sanitize_default_query(q["question"])}]))

    res = timed(run, sel)
    rows = [{"dataset": ds, "qid": str(q.get("query_id", q.get("qid", ""))), "method": "bm25_llm_q2e", "total_ms": ms} for q, (ms, _) in zip(sel, res)]
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_parquet(os.path.join(out_dir, f"latency_{ds}_llm.parquet"), index=False)
    print(ds, "bm25_llm_q2e", f"median {np.median([ms for ms, _ in res]):.1f} ms", flush=True)


def stage_summary(out_dir: str) -> None:
    parts = []
    for ds in CORPORA:
        for p in ("base", "llm"):
            path = os.path.join(out_dir, f"latency_{ds}_{p}.parquet")
            if os.path.exists(path):
                parts.append(pd.read_parquet(path))
    if not parts:
        raise SystemExit(f"no latency parquets found in {out_dir}")
    df = pd.concat(parts, ignore_index=True)
    per = df.groupby(["method", "dataset"])[["total_ms"] + STAGES].median()
    per.round(3).to_csv(os.path.join(out_dir, "latency_summary.csv"))
    med = per.total_ms.unstack("dataset")
    summary = pd.DataFrame(
        {
            "median_of_medians_ms": med.median(axis=1),
            "added_over_bm25_ms_median": (med - med.loc["bm25"]).median(axis=1),
            "added_over_bm25_ms_min": (med - med.loc["bm25"]).min(axis=1),
            "added_over_bm25_ms_max": (med - med.loc["bm25"]).max(axis=1),
        }
    )
    summary.round(1).to_csv(os.path.join(out_dir, "latency_methods.csv"))
    print(med.round(1).to_string(), flush=True)
    print(summary.round(1).to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["corpus", "summary"])
    ap.add_argument("--corpus", choices=CORPORA)
    ap.add_argument("--part", choices=["base", "llm"], default="base")
    ap.add_argument("--threads", type=int, default=THREADS)
    ap.add_argument("--out-dir", default="results/runs/latency")
    a = ap.parse_args()
    if a.stage == "summary":
        stage_summary(a.out_dir)
    elif a.part == "llm":
        if not a.corpus:
            ap.error("--corpus is required")
        stage_llm(a.corpus, a.out_dir)
    else:
        if not a.corpus:
            ap.error("--corpus is required")
        stage_base(a.corpus, a.out_dir, threads=a.threads)


if __name__ == "__main__":
    main()
