#!/usr/bin/env python3
"""Verify output equivalence of the in-memory CPU ONNX query engine against the reference pipeline.

  python scripts/check_inram_equivalence.py --corpus fiqa
  python scripts/check_inram_equivalence.py --corpus hotpotqa --threads 4

For every evaluated query of the collection (results/queries/<c>.txt), compares:
  1. Gate 1 candidates from crve.pipeline.inram.Gate1 against crve.pipeline.gate1.candidates;
  2. Gate 2 top-5 terms from in-memory CPU ONNX FP32 (4 threads) against the reference Gate 2 top-5;
  3. Maximum absolute component difference between the ONNX Runtime and PyTorch FP32 query vectors.

Across all 25 BEIR and BRIGHT collections (33,624 queries), CPU ONNX selects the identical top-5 terms
on 33,623 queries; the single tie-broken HotpotQA query leaves all retrieval metrics unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--profiles-dir", default=None)
    ap.add_argument("--sidecar-root", default=None)
    ap.add_argument("--out-dir", default="results/runs/equivalence")
    a = ap.parse_args()

    from crve.pipeline import assets as B
    from crve.pipeline import common as C
    from crve.pipeline import gate1 as G1
    from crve.pipeline import gate2 as G2
    from crve.pipeline import inram as IG
    from crve.scoring.context_evidence import encode_queries
    from evaluation.benchmark_loader import BenchmarkLoader

    C.pin_terrier()
    ds = a.corpus
    t0 = time.time()
    q_ids = C.queries(ds)
    profiles_dir = a.profiles_dir or C.GATE1_DIR
    sidecar_root = a.sidecar_root or C.SIDECAR_DIR

    ref_cands = G1.candidates(ds, q_ids, profiles_dir, 42)
    ref_top5 = G2.top5(ds, ref_cands, C.sidecar_dir(ds, sidecar_root))

    g1_cfg = G1.g1_with_seed(42)
    pt = B.init_terrier(g1_cfg)
    idx, n_docs = B.open_index(pt, ds)
    gate1 = IG.Gate1(ds, g1_cfg, pt, idx, n_docs, ppmi_dir=C.GATE1_DIR, profiles_dir=profiles_dir)
    gate2 = IG.Gate2(ds, store=sidecar_root)
    enc = IG.Encoder(threads=a.threads)

    qs, _ = BenchmarkLoader.load_queries(ds)
    by_id = {str(q.get("query_id", q.get("qid", ""))): q for q in qs}
    qtext = BenchmarkLoader.load_query_texts_only(ds)
    qv_ref = encode_queries({(ds, x): qtext[x] for x in q_ids}, device="cpu", seed=42)

    cand_mis, top5_mis, max_diff, examples = 0, 0, 0.0, []
    for x in q_ids:
        q = by_id[x]
        _, cands = gate1(str(q.get("question", q.get("query", ""))))
        if cands != ref_cands[x]:
            cand_mis += 1
        v_onnx = enc(qtext[x])
        v_torch = qv_ref[(ds, x)].astype(np.float32)
        max_diff = max(max_diff, float(np.abs(v_onnx - v_torch).max()))
        top = gate2.rank(v_onnx, cands)
        if top != ref_top5[x]:
            top5_mis += 1
            if len(examples) < 5:
                examples.append({"qid": x, "reference": ref_top5[x], "inram_onnx": top})

    res = {
        "collection": ds,
        "queries": len(q_ids),
        "encoder": "onnxruntime_cpu_fp32",
        "threads": a.threads,
        "candidate_mismatches": cand_mis,
        "top5_mismatches": top5_mis,
        "max_abs_vector_difference": max_diff,
        "examples": examples,
        "seconds": round(time.time() - t0, 1),
    }
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, f"equivalence_{ds}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
