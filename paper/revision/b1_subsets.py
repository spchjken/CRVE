#!/usr/bin/env python3
"""
B1 (first-round reviews): gains of CRVE (S2) and its differences from the four baselines on query subsets of decreasing
exposure. Read-only re-aggregation of stored per-query results; no retrieval.

  python paper/revision/b1_subsets.py      (from the repository root)

Subsets of the 33,624 evaluated queries (results/queries/<c>.txt):
  all        every evaluated query (the paper's main tables)
  held_out   the 30,541 queries of 11 BEIR collections that no expansion run had used before the full-query test
             (results/full_queries/queries.csv, role "fresh"); Table 3a of the paper
  untouched  held_out without the 568 queries that pre-lab expansion systems (V7 traces, V8 audits) had run on:
             all held-out queries of SciFact, NFCorpus and FiQA, and 47 of Quora (LEGACY_QUORA below)
Writes paper/output/revision/B1_subset_gains.csv. Intervals: 95% percentile, queries resampled within each collection,
10,000 replicates, seed 42, collections fixed (as in the paper).
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import GROUP_NAME, OUT, OVER, RES, UNDER, group_of, rel  # noqa: E402
from reviewer_analyses import load_per_query  # noqa: E402

OUTDIR = os.path.join(OUT, "revision")
LEGACY_ALL = {"scifact", "nfcorpus", "fiqa"}  # every held-out query of these was touched by V7 traces
REPS, SEED = 10000, 42


def legacy_quora():
    """The 47 held-out Quora queries in the V8 audit (results of the pre-lab audit are not shipped; ids kept here)."""
    p = os.path.join(HERE, "legacy_quora_qids.txt")
    return set(open(p).read().split())


def strat_ci(parts):
    """parts: list of per-collection difference arrays. Macro mean and 95% interval, queries resampled within collections."""
    rng = np.random.default_rng(SEED)
    acc = np.zeros(REPS)
    for d in parts:
        m = np.empty(REPS)
        for s in range(0, REPS, 500):
            k = min(500, REPS - s)
            m[s:s + k] = d[rng.integers(0, len(d), size=(k, len(d)))].mean(axis=1)
        acc += m
    acc /= len(parts)
    return float(np.mean([d.mean() for d in parts])), float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))


def main():
    pq = load_per_query()
    fresh = pd.read_csv(f"{RES}/full_queries/queries.csv", dtype=str)
    fresh = fresh[fresh.role == "fresh"]
    held = set(zip(fresh.dataset, fresh.qid))
    lq = legacy_quora()
    if len(lq) != 47:
        raise SystemExit(f"expected 47 legacy Quora ids, got {len(lq)}")
    pq["key"] = list(zip(pq.dataset, pq.qid.astype(str)))
    pq["held_out"] = pq.key.isin(held)
    pq["untouched"] = pq.held_out & ~pq.dataset.isin(LEGACY_ALL) & ~((pq.dataset == "quora") & pq.qid.astype(str).isin(lq))
    n_all = pq[(pq.method == "CRVE") & (pq.base == "BM25")]
    print("queries:", len(n_all), int(n_all.held_out.sum()), int(n_all.untouched.sum()), flush=True)
    rows = []
    for subset in ("all", "held_out", "untouched"):
        s = pq if subset == "all" else pq[pq[subset]]
        for g, corp in (("under_1M", UNDER), ("over_1M", OVER)):
            for nm in ("BM25", "DPH"):
                x = s[(s.group == g) & (s.base == nm)]
                crve = x[x.method == "CRVE"].set_index(["dataset", "qid"])
                colls = sorted(crve.index.get_level_values(0).unique())
                base_lvl = float(np.mean([crve.loc[c].b.mean() for c in colls]))
                mean, lo, hi = strat_ci([crve.loc[c].d.to_numpy() for c in colls])
                row = {"subset": subset, "group": GROUP_NAME[g], "base": nm, "collections": len(colls), "queries": len(crve),
                       "collection_list": ";".join(colls), "crve_gain": mean, "crve_gain_low": lo, "crve_gain_high": hi,
                       "crve_gain_rel_pct": rel(mean, base_lvl)}
                for b in ("RM3", "Bo1", "BGE-QE", "LLM-Q2E"):
                    other = x[x.method == b].set_index(["dataset", "qid"]).reindex(crve.index)
                    diff = [(crve.loc[c].x - other.loc[c].x).to_numpy() for c in colls]
                    m2, l2, h2 = strat_ci(diff)
                    lvl = float(np.mean([other.loc[c].x.mean() for c in colls]))
                    row.update({f"crve_minus_{b}": m2, f"crve_minus_{b}_low": l2, f"crve_minus_{b}_high": h2,
                                f"crve_minus_{b}_rel_pct": rel(m2, lvl)})
                rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs(OUTDIR, exist_ok=True)
    df.to_csv(f"{OUTDIR}/B1_subset_gains.csv", index=False)
    print(df.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
