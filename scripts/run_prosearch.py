#!/usr/bin/env python3
"""Run frozen CRVE (S2 vs. six random chunk stores) and fixed baselines on the six ProSearch domains.

  python scripts/run_prosearch.py index        # Terrier indexes for the six ProSearch domains
  python scripts/run_prosearch.py pool         # 10,000-term vocabulary pools
  python scripts/run_prosearch.py build        # single-pass fast_build: S2 + 6 random stores + PPMI + profiles
  python scripts/run_prosearch.py crve         # Gate 1, Gate 2, and BM25/DPH evaluation for base, S2, random_s{42,1..5}
  python scripts/run_prosearch.py baselines    # RM3, Bo1, BGE-QE, and (with Ollama) LLM-Q2E at fixed settings

Writes all outputs to results/runs/prosearch/ (ignored by git). All CRVE settings are frozen to the paper defaults.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

import pandas as pd  # noqa: E402

DOMAINS = (
    "beir_pro_cell_culture",
    "beir_pro_electrochemistry",
    "beir_pro_immunotechnology",
    "beir_pro_inorganic_materials",
    "beir_pro_organic_synthesis",
    "beir_pro_polymer_materials",
)
RANDOM_SEEDS = (42, 1, 2, 3, 4, 5)
BUILD_ROOT = "data/cache/prosearch"
OUT_ROOT = "results/runs/prosearch"


def stage_index(corpora) -> None:
    from crve.pipeline import common as C
    from evaluation.baselines.pyterrier_harness import PyTerrierIndexManager, init_pyterrier

    C.pin_terrier()
    init_pyterrier(mem=3072)
    mgr = PyTerrierIndexManager(cache_dir="data/cache/terrier_indices")
    for ds in corpora:
        res = mgr.build_or_load_indices(ds)
        n = int(res["index_default"].getCollectionStatistics().getNumberOfDocuments())
        print(ds, "indexed", n, flush=True)


def stage_pool(corpora) -> None:
    from crve.pipeline import assets as B
    from crve.pipeline import common as C
    from crve.pipeline import gate1 as G1

    C.pin_terrier()
    pt = B.init_terrier(G1.g1_with_seed(42))
    os.makedirs(C.GATE1_DIR, exist_ok=True)
    for ds in corpora:
        idx, n = B.open_index(pt, ds)
        df, cf, idf = B.lexicon_maps(idx, n)
        terms, n_el = B.build_pool_v2(df, cf, idf, n, 10000)
        with open(C.pool_file(ds), "w", encoding="utf-8") as f:
            json.dump(B.pool_record(ds, terms, n_el), f)
        print(ds, "pool", len(terms), flush=True)


def stage_build(corpora) -> None:
    for ds in corpora:
        out = os.path.join(BUILD_ROOT, ds)
        cmd = [
            sys.executable,
            "-u",
            "scripts/fast_build.py",
            "--corpus",
            ds,
            "--out",
            out,
            "--all-query-anchors",
            "--random-seeds",
            ",".join(map(str, RANDOM_SEEDS)),
            "--report",
            os.path.join(OUT_ROOT, "build", f"{ds}.json"),
        ]
        subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONHASHSEED": "42"})


def stage_crve(corpora) -> None:
    from crve.pipeline import common as C
    from crve.pipeline import gate1 as G1
    from crve.pipeline import gate2 as G2
    from crve.pipeline import retrieval as R
    from evaluation.benchmark_loader import BenchmarkLoader

    C.pin_terrier()
    os.makedirs(os.path.join(OUT_ROOT, "sets"), exist_ok=True)
    os.makedirs(os.path.join(OUT_ROOT, "outcomes"), exist_ok=True)

    # Compute Gate 1 and Gate 2 for every domain before patching Retriever to NoOp.
    all_sets = {}
    for ds in corpora:
        t0 = time.time()
        g1_dir = os.path.join(BUILD_ROOT, ds, "gate1")
        G1.ppmi_dir = lambda _ds, d=g1_dir: d
        qs, _ = BenchmarkLoader.load_queries(ds)
        q_ids = sorted(str(x["query_id"]) for x in qs)
        cands = G1.candidates(ds, q_ids, g1_dir, 42)
        stores = {"S2": os.path.join(BUILD_ROOT, ds, "S2"), **{f"random_s{s}": os.path.join(BUILD_ROOT, ds, "random", f"s{s}") for s in RANDOM_SEEDS}}
        rows = []
        for arm, path in stores.items():
            t5 = G2.top5(ds, cands, path)
            rows += [{"dataset": ds, "qid": x, "arm": arm, "terms": list(t5[x])} for x in q_ids]
        df_sets = pd.DataFrame(rows)
        df_sets.to_parquet(os.path.join(OUT_ROOT, "sets", f"sets_{ds}.parquet"), index=False)
        all_sets[ds] = df_sets
        print(ds, "lists", len(q_ids), f"{time.time() - t0:.1f}s", flush=True)

    R.patch_path_f()
    for ds in corpora:
        t0 = time.time()
        out = R.live_outcomes(ds, all_sets[ds])
        out.to_parquet(os.path.join(OUT_ROOT, "outcomes", f"outcomes_{ds}.parquet"), index=False)
        print(ds, "live", len(out), f"{time.time() - t0:.1f}s", flush=True)


def stage_baselines(corpora, skip_llm: bool = False) -> None:
    from crve.pipeline import baselines as BL
    from crve.pipeline import common as C
    from evaluation.benchmark_loader import BenchmarkLoader

    C.pin_terrier()
    os.makedirs(os.path.join(OUT_ROOT, "baselines"), exist_ok=True)
    for ds in corpora:
        qs, qrels = BenchmarkLoader.load_queries(ds)
        q_ids = sorted(str(x["query_id"]) for x in qs)
        BL.run_prf(ds, q_ids, os.path.join(OUT_ROOT, "baselines", "runs"))
        if not skip_llm:
            BL.run_qe(ds, q_ids, os.path.join(OUT_ROOT, "baselines", "runs"))
        print(ds, "baselines done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["index", "pool", "build", "crve", "baselines"])
    ap.add_argument("--corpus", choices=DOMAINS, default=None)
    ap.add_argument("--skip-llm", action="store_true", help="skip LLM-Q2E / BGE-QE stage when Ollama is not running")
    a = ap.parse_args()
    corpora = [a.corpus] if a.corpus else list(DOMAINS)
    if a.stage == "index":
        stage_index(corpora)
    elif a.stage == "pool":
        stage_pool(corpora)
    elif a.stage == "build":
        stage_build(corpora)
    elif a.stage == "crve":
        stage_crve(corpora)
    elif a.stage == "baselines":
        stage_baselines(corpora, skip_llm=a.skip_llm)


if __name__ == "__main__":
    main()
