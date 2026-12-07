#!/usr/bin/env python3
"""
Revision analyses: query-level risk (A1) and multi-threshold collection loss sensitivity (A2).
Read-only re-aggregation of stored per-query results under results/; no retrieval, no new runs.

  python paper/revision/reviewer_analyses.py      (from the repository root)

A1  Query-level risk per method: shares of queries helped / unchanged / hurt, size of the losses.
A2  Collections lowered at several loss thresholds, absolute and relative.

Writes paper/output/revision/A1_query_risk.csv, A2_thresholds.csv and checks.csv. Every method is
measured against its own base run, as in Table 4 of the paper (CRVE against our base, the baselines
against the base run of the baselines), on the query set of CRVE.
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import GROUP_NAME, OUT, OVER, RES, UNDER, group_of  # noqa: E402

OUTDIR = os.path.join(OUT, "revision")
GROUPS = (("under_1M", UNDER), ("over_1M", OVER))
BASELINES = ("RM3", "Bo1", "BGE-QE", "LLM-Q2E")
METHODS = ("CRVE",) + BASELINES
CHECKS = []


def check(item, what, ours, ref, tol=1e-9):
    ok = (ours == ref) if isinstance(ref, str) else bool(abs(float(ours) - float(ref)) <= tol)
    CHECKS.append({"item": item, "check": what, "computed": ours, "reference": ref, "ok": ok})
    if not ok:
        print(f"CHECK FAILED: {item}: {what}: {ours} vs {ref}", flush=True)


# ------------------------------------------------------------------------------------------------------------ data
def load_per_query():
    """One row per (collection, base, method, query): the method's nDCG@10, its own base's nDCG@10 and the difference."""
    parts = []
    for ds in UNDER + OVER:
        o = pd.read_parquet(f"{RES}/feature_sidecar/outcomes_{ds}.parquet", columns=["qid", "model", "arm", "ndcg10"])
        p = pd.read_parquet(f"{RES}/prf_comparison/per_query_{ds}.parquet", columns=["qid", "method", "ndcg10"])
        for model, nm in (("bm25", "BM25"), ("dph", "DPH")):
            w = o[o.model == model].pivot_table(index="qid", columns="arm", values="ndcg10", aggfunc="first")
            qs = w.index
            if w[["S2", "base"]].isna().any().any():
                raise SystemExit(f"{ds} {model}: S2 and base query sets differ")
            parts.append(pd.DataFrame({"dataset": ds, "base": nm, "method": "CRVE", "qid": qs, "x": w["S2"].values, "b": w["base"].values}))
            hb = p[p.method == f"{nm} (harness)"].set_index("qid").ndcg10.reindex(qs)
            for x in BASELINES:
                bx = p[p.method == f"{nm}+{x}"].set_index("qid").ndcg10.reindex(qs)
                if bx.isna().any() or hb.isna().any():
                    raise SystemExit(f"{ds} {nm}+{x}: missing queries of S2's set")
                parts.append(pd.DataFrame({"dataset": ds, "base": nm, "method": x, "qid": qs, "x": bx.values, "b": hb.values}))
        del o, p
    df = pd.concat(parts, ignore_index=True)
    df["d"] = df.x - df.b
    df["group"] = df.dataset.map(group_of)
    return df


# -------------------------------------------------------------------------------------------------------------- A1
def a1(df):
    rows = []
    ri_ref = pd.read_csv(f"{RES}/paper_posthoc/a_robustness_index.csv")
    for g, _ in GROUPS:
        for nm in ("BM25", "DPH"):
            for m in METHODS:
                s = df[(df.group == g) & (df.base == nm) & (df.method == m)]
                d = s.d.to_numpy()
                hurt, helped = d[d < 0], d[d > 0]
                per = s.groupby("dataset").d.agg(helped=lambda v: (v > 0).mean(), hurt=lambda v: (v < 0).mean())
                row = {"group": GROUP_NAME[g], "base": nm, "method": m, "collections": s.dataset.nunique(), "queries": len(d),
                       "helped_pct": 100 * (d > 0).mean(), "unchanged_pct": 100 * (d == 0).mean(), "hurt_pct": 100 * (d < 0).mean(),
                       "helped_pct_macro": 100 * per.helped.mean(), "hurt_pct_macro": 100 * per.hurt.mean(),
                       "mean_gain_when_helped": float(helped.mean()) if len(helped) else np.nan,
                       "mean_loss_when_hurt": float(-hurt.mean()) if len(hurt) else np.nan,
                       "median_loss_when_hurt": float(-np.median(hurt)) if len(hurt) else np.nan,
                       "p90_loss_when_hurt": float(-np.percentile(hurt, 10)) if len(hurt) else np.nan,
                       "loss_over_0.1_pct": 100 * (d < -0.1).mean(), "gain_over_0.1_pct": 100 * (d > 0.1).mean(),
                       "mean_change_pooled": float(d.mean())}
                if g == "under_1M":  # Quora holds 70% of the queries under 1M; the pooled shares without it
                    q = s[s.dataset != "quora"].d.to_numpy()
                    row.update({"helped_pct_no_quora": 100 * (q > 0).mean(), "unchanged_pct_no_quora": 100 * (q == 0).mean(),
                                "hurt_pct_no_quora": 100 * (q < 0).mean()})
                # cross-check: robustness index of Table 4 = (helped - hurt) share, pooled and per-collection mean
                ref_method = f"{nm}+S2" if m == "CRVE" else f"{nm}+{m}"
                r = ri_ref[(ri_ref.group == g) & (ri_ref.method == ref_method)].iloc[0]
                check("A1", f"{g} {ref_method} pooled robustness index vs a_robustness_index.csv",
                      (row["helped_pct"] - row["hurt_pct"]) / 100, r.ri_pooled)
                check("A1", f"{g} {ref_method} per-collection robustness index vs a_robustness_index.csv",
                      (row["helped_pct_macro"] - row["hurt_pct_macro"]) / 100, r.ri_macro)
                rows.append(row)
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------------------------------------------- A2
ABS = (0.001, 0.002, 0.005, 0.01, 0.02)
RELT = (0.01, 0.02, 0.05)


def a2(df):
    rows = []
    risk_ref = pd.read_csv(f"{RES}/paper_posthoc/a_risk_profile.csv")
    c = df.groupby(["group", "base", "method", "dataset"]).agg(gain=("d", "mean"), base_level=("b", "mean")).reset_index()
    for g, _ in GROUPS:
        for nm in ("BM25", "DPH"):
            for m in METHODS:
                s = c[(c.group == g) & (c.base == nm) & (c.method == m)]
                row = {"group": GROUP_NAME[g], "base": nm, "method": m, "collections": len(s)}
                for t in ABS:
                    row[f"below_-{t}"] = int((s.gain < -t).sum())
                for t in RELT:
                    row[f"below_-{int(100 * t)}pct_of_base"] = int((s.gain < -t * s.base_level).sum())
                row["above_+0.005"] = int((s.gain > 0.005).sum())
                ref_method = f"{nm}+S2" if m == "CRVE" else f"{nm}+{m}"
                r = risk_ref[(risk_ref.group == g) & (risk_ref.method == ref_method)].iloc[0]
                check("A2", f"{g} {ref_method} collections below -0.005 vs a_risk_profile.csv", row["below_-0.005"], r["corpora_below_-0.005"], 0)
                check("A2", f"{g} {ref_method} collections above +0.005 vs a_risk_profile.csv", row["above_+0.005"], r["corpora_above_+0.005"], 0)
                rows.append(row)
    out = pd.DataFrame(rows)
    # all 25 collections together (the abstract's count)
    allc = []
    for nm in ("BM25", "DPH"):
        for m in METHODS:
            s = c[(c.base == nm) & (c.method == m)]
            row = {"group": "all 25", "base": nm, "method": m, "collections": len(s)}
            for t in ABS:
                row[f"below_-{t}"] = int((s.gain < -t).sum())
            for t in RELT:
                row[f"below_-{int(100 * t)}pct_of_base"] = int((s.gain < -t * s.base_level).sum())
            row["above_+0.005"] = int((s.gain > 0.005).sum())
            allc.append(row)
    return pd.concat([out, pd.DataFrame(allc)], ignore_index=True)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    pq = load_per_query()
    r1 = a1(pq)
    r1.to_csv(f"{OUTDIR}/A1_query_risk.csv", index=False)
    r2 = a2(pq)
    r2.to_csv(f"{OUTDIR}/A2_thresholds.csv", index=False)
    ck = pd.DataFrame(CHECKS)
    ck.to_csv(f"{OUTDIR}/checks.csv", index=False)
    print(f"checks: {int(ck.ok.sum())}/{len(ck)} ok", flush=True)
    if not ck.ok.all():
        raise SystemExit("some cross-checks failed")


if __name__ == "__main__":
    main()
