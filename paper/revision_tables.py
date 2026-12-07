#!/usr/bin/env python3
"""Regenerate and verify all revision tables (Supplementary Sections S3-S4, gate ablations, CPU gate time, query provenance).

Writes into paper/output/:
  TS7 (.csv, _rounded.csv)         Table S7: Query-level risk across all four groups (BM25/DPH x under/over 1M)
  TS8 (.csv, _rounded.csv)         Table S8: Collection-level loss threshold sensitivity (all 25 collections, BM25 & DPH)
  TS9 (.csv, _rounded.csv)         Table S9: Out-of-sample ProSearch S2 vs. base and 6 random chunk stores (5 metrics)
  TS10 (.csv, _rounded.csv)        Table S10: ProSearch descriptive follow-up CRVE vs. 4 fixed baselines (nDCG@10, Holm CI)
  TR_gates (.csv, _rounded.csv)    25-collection post-hoc gate ablations (CRVE - POOL, MEAN, COOC, LEX)
  TR_gate_time (.csv, _rounded.csv) CPU gate time CRVE vs. POOL on five representative collections
  TR_provenance (.csv)             Query provenance partition across the 25 collections (Table R1.6)
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "revision"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import GROUP_NAME, NAME, OUT, OVER, RES, UNDER, write  # noqa: E402
import reviewer_analyses as RA  # noqa: E402

issues = []


def check(cond: bool, msg: str) -> None:
    print(("OK  " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        issues.append(msg)


def stage_S7_S8():
    pq = RA.load_per_query()
    RA.CHECKS.clear()
    a1 = RA.a1(pq)
    a2 = RA.a2(pq)
    check(all(c["ok"] for c in RA.CHECKS), f"TS7/TS8 reviewer_analyses cross-checks: {sum(c['ok'] for c in RA.CHECKS)}/{len(RA.CHECKS)}")

    ts7 = a1[["group", "base", "method", "collections", "queries", "helped_pct", "unchanged_pct", "hurt_pct",
              "mean_loss_when_hurt", "loss_over_0.1_pct", "helped_pct_no_quora", "unchanged_pct_no_quora", "hurt_pct_no_quora"]].copy()
    write("TS7", ts7, pct_cols=["helped_pct", "unchanged_pct", "hurt_pct", "loss_over_0.1_pct",
          "helped_pct_no_quora", "unchanged_pct_no_quora", "hurt_pct_no_quora"],
          level_cols=["mean_loss_when_hurt"], int_cols=["collections", "queries"])

    # Verify Quora-excluded under-1M BM25 CRVE prose figures (17.0%, 73.0%, 10.1%).
    r_crve = ts7[(ts7.group == "under 1M") & (ts7.base == "BM25") & (ts7.method == "CRVE")].iloc[0]
    check(round(r_crve.helped_pct_no_quora, 1) == 17.0 and round(r_crve.unchanged_pct_no_quora, 1) == 73.0 and round(r_crve.hurt_pct_no_quora, 1) == 10.1,
          f"TS7 under 1M BM25 CRVE excl. Quora: {r_crve.helped_pct_no_quora:.1f}% / {r_crve.unchanged_pct_no_quora:.1f}% / {r_crve.hurt_pct_no_quora:.1f}%")

    a2_all = a2[a2.group == "all 25"].copy()
    ts8_rows = []
    thresh_cols = [
        ("> 0.001", "below_-0.001"),
        ("> 0.002", "below_-0.002"),
        ("> 0.005 (paper)", "below_-0.005"),
        ("> 0.01", "below_-0.01"),
        ("> 0.02", "below_-0.02"),
        ("> 1% of base", "below_-1pct_of_base"),
        ("> 5% of base", "below_-5pct_of_base"),
    ]
    for base in ("BM25", "DPH"):
        sub = a2_all[a2_all.base == base].set_index("method")
        for label, col in thresh_cols:
            ts8_rows.append({
                "base": base,
                "threshold": label,
                "CRVE": int(sub.loc["CRVE", col]),
                "RM3": int(sub.loc["RM3", col]),
                "Bo1": int(sub.loc["Bo1", col]),
                "BGE-QE": int(sub.loc["BGE-QE", col]),
                "LLM-Q2E": int(sub.loc["LLM-Q2E", col]),
            })
    ts8 = pd.DataFrame(ts8_rows)
    write("TS8", ts8, int_cols=["CRVE", "RM3", "Bo1", "BGE-QE", "LLM-Q2E"])
    check(int(ts8[(ts8.base == "BM25") & (ts8.threshold == "> 0.005 (paper)")]["CRVE"].iloc[0]) == 1, "TS8 BM25 >0.005 CRVE == 1")
    check(int(ts8[(ts8.base == "DPH") & (ts8.threshold == "> 0.005 (paper)")]["CRVE"].iloc[0]) == 2, "TS8 DPH >0.005 CRVE == 2")


def stage_S9_S10():
    ps = f"{RES}/prosearch"
    s2 = pd.read_csv(f"{ps}/s2_summary.csv")
    an_s2 = json.load(open(f"{ps}/s2_analysis.json", encoding="utf-8"))
    an_prf = json.load(open(f"{ps}/baselines_analysis.json", encoding="utf-8"))
    gains = pd.read_csv(f"{ps}/baselines_gains.csv")

    # Cross-check ProSearch S2 per-domain outcomes against s2_summary.csv macro means.
    outcomes = pd.concat(
        [pd.read_parquet(f"{ps}/s2_outcomes/beir_{dom}.parquet") for dom in sorted(json.load(open(f"{ps}/prepare.json")))],
        ignore_index=True,
    )
    check(int(outcomes[(outcomes.model == "bm25") & (outcomes.arm == "base")].shape[0]) == 1515,
          "TS9 ProSearch query count == 1,515")

    metrics_order = ("ndcg10", "ndcg20", "ndcg50", "recall100", "recall1000")
    ts9_rows = []
    for model in ("bm25", "dph"):
        base_lvl = an_prf["level"][f"{model.upper()} (CRVE)"]
        for m in metrics_order:
            r_sb = s2[(s2.model == model) & (s2.metric == m) & (s2.contrast == "S2 - base")].iloc[0]
            r_rb = s2[(s2.model == model) & (s2.metric == m) & (s2.contrast == "random_mean - base")].iloc[0]
            r_sr = s2[(s2.model == model) & (s2.metric == m) & (s2.contrast == "S2 - random_mean")].iloc[0]
            # Verify point mean from raw per-query outcomes
            sub_m = outcomes[outcomes.model == model]
            dom_s2 = sub_m[sub_m.arm == "S2"].groupby("dataset")[m].mean()
            dom_base = sub_m[sub_m.arm == "base"].groupby("dataset")[m].mean()
            check(abs(float((dom_s2 - dom_base).mean()) - float(r_sb.macro)) < 1e-9,
                  f"TS9 {model} {m} S2 - base matches raw per-query outcomes")
            b_val = float(base_lvl[m])
            ts9_rows.append({
                "retriever": model.upper(),
                "metric": m,
                "base_level": b_val,
                "s2_minus_base": float(r_sb.macro),
                "s2_minus_base_rel_pct": 100.0 * float(r_sb.macro) / b_val,
                "s2_minus_base_ci95_low": float(r_sb.ci95_low),
                "s2_minus_base_ci95_high": float(r_sb.ci95_high),
                "rand_minus_base": float(r_rb.macro),
                "rand_minus_base_rel_pct": 100.0 * float(r_rb.macro) / b_val,
                "rand_minus_base_ci95_low": float(r_rb.ci95_low),
                "rand_minus_base_ci95_high": float(r_rb.ci95_high),
                "s2_minus_rand": float(r_sr.macro),
                "s2_minus_rand_rel_pct": 100.0 * float(r_sr.macro) / b_val,
                "s2_minus_rand_ci95_low": float(r_sr.ci95_low),
                "s2_minus_rand_ci95_high": float(r_sr.ci95_high),
            })
    ts9 = pd.DataFrame(ts9_rows)
    write("TS9", ts9,
          delta_cols=["s2_minus_base", "s2_minus_base_ci95_low", "s2_minus_base_ci95_high",
                      "rand_minus_base", "rand_minus_base_ci95_low", "rand_minus_base_ci95_high",
                      "s2_minus_rand", "s2_minus_rand_ci95_low", "s2_minus_rand_ci95_high"],
          level_cols=["base_level"],
          pct_cols=["s2_minus_base_rel_pct", "rand_minus_base_rel_pct", "s2_minus_rand_rel_pct"])

    # TS10: Descriptive follow-up CRVE vs. 4 fixed baselines on ProSearch (nDCG@10, Holm-adjusted CI)
    # Recompute domain risk (>0.005 drop) directly from baselines_per_query.parquet
    bpq = pd.read_parquet(f"{ps}/baselines_per_query.parquet")
    ts10_rows = []
    for method in ("Base", "CRVE", "RM3", "Bo1", "BGE-QE", "LLM-Q2E"):
        row = {"method": method}
        for base in ("BM25", "DPH"):
            lvl = an_prf["level"]
            if method == "Base":
                row[f"{base}_ndcg10"] = float(lvl[f"{base} (CRVE)"]["ndcg10"])
                row[f"{base}_gain"] = np.nan
                row[f"{base}_gain_rel_pct"] = np.nan
                row[f"{base}_crve_minus"] = np.nan
                row[f"{base}_crve_minus_rel_pct"] = np.nan
                row[f"{base}_holm_low"] = np.nan
                row[f"{base}_holm_high"] = np.nan
                row[f"{base}_domains_below_0005"] = np.nan
            elif method == "CRVE":
                g = gains[gains.method == f"{base}+CRVE"].iloc[0]
                row[f"{base}_ndcg10"] = float(lvl[f"{base}+CRVE"]["ndcg10"])
                row[f"{base}_gain"] = float(g.gain)
                row[f"{base}_gain_rel_pct"] = 100.0 * float(g.relative_to_base)
                row[f"{base}_crve_minus"] = np.nan
                row[f"{base}_crve_minus_rel_pct"] = np.nan
                row[f"{base}_holm_low"] = np.nan
                row[f"{base}_holm_high"] = np.nan
                sub_m = outcomes[outcomes.model == base.lower()]
                diff_dom = sub_m[sub_m.arm == "S2"].groupby("dataset").ndcg10.mean() - sub_m[sub_m.arm == "base"].groupby("dataset").ndcg10.mean()
                n_drop = int((diff_dom < -0.005).sum())
                check(n_drop == int(g["domains_below_-0.005"]), f"TS10 {base}+CRVE domains below -0.005: {n_drop}")
                row[f"{base}_domains_below_0005"] = n_drop
            else:
                g = gains[gains.method == f"{base}+{method}"].iloc[0]
                h = an_prf["ndcg10"][f"{base}+CRVE - {base}+{method}"]
                m_lvl = float(lvl[f"{base}+{method}"]["ndcg10"])
                row[f"{base}_ndcg10"] = m_lvl
                row[f"{base}_gain"] = float(g.gain)
                row[f"{base}_gain_rel_pct"] = 100.0 * float(g.relative_to_base)
                row[f"{base}_crve_minus"] = float(h["macro"])
                row[f"{base}_crve_minus_rel_pct"] = 100.0 * float(h["macro"]) / m_lvl
                row[f"{base}_holm_low"] = float(h["interval"][0])
                row[f"{base}_holm_high"] = float(h["interval"][1])
                d_m = bpq[bpq.arm == f"{base}+{method}"].groupby("dataset").ndcg10.mean()
                d_b = bpq[bpq.arm == f"{base} (harness)"].groupby("dataset").ndcg10.mean()
                n_drop = int(((d_m - d_b) < -0.005).sum())
                check(n_drop == int(g["domains_below_-0.005"]), f"TS10 {base}+{method} domains below -0.005: {n_drop}")
                row[f"{base}_domains_below_0005"] = n_drop
        ts10_rows.append(row)
    ts10 = pd.DataFrame(ts10_rows)
    write("TS10", ts10,
          delta_cols=["BM25_gain", "BM25_crve_minus", "BM25_holm_low", "BM25_holm_high",
                      "DPH_gain", "DPH_crve_minus", "DPH_holm_low", "DPH_holm_high"],
          level_cols=["BM25_ndcg10", "DPH_ndcg10"],
          pct_cols=["BM25_gain_rel_pct", "BM25_crve_minus_rel_pct", "DPH_gain_rel_pct", "DPH_crve_minus_rel_pct"],
          int_cols=["BM25_domains_below_0005", "DPH_domains_below_0005"])
    # Check domain risk counts match report
    idx10 = ts10.set_index("method")
    check([int(idx10.loc[m, "BM25_domains_below_0005"]) for m in ("CRVE", "RM3", "Bo1", "BGE-QE", "LLM-Q2E")] == [1, 5, 1, 5, 0],
          "TS10 ProSearch BM25 domains lowered >0.005 == [1, 5, 1, 5, 0]")
    check([int(idx10.loc[m, "DPH_domains_below_0005"]) for m in ("CRVE", "RM3", "Bo1", "BGE-QE", "LLM-Q2E")] == [0, 3, 1, 6, 0],
          "TS10 ProSearch DPH domains lowered >0.005 == [0, 3, 1, 6, 0]")


def stage_gates_and_provenance():
    rg = pd.read_csv(f"{RES}/revision_gates/summary.csv")
    # Cross-check macro means directly against stored per-query outcomes across all 25 collections
    # (arm A = CRVE S2 from feature_sidecar/outcomes_<ds>.parquet; POOL/MEAN/COOC/LEX from revision_gates/).
    parts_a = []
    for ds in UNDER + OVER:
        fs = pd.read_parquet(f"{RES}/feature_sidecar/outcomes_{ds}.parquet", columns=["dataset", "qid", "model", "arm", "ndcg10", "recall1000"])
        parts_a.append(fs[fs.arm == "S2"].assign(arm="A"))
    out_all = pd.concat(
        parts_a + [pd.read_parquet(f"{RES}/revision_gates/outcomes_{ds}.parquet", columns=["dataset", "qid", "model", "arm", "ndcg10", "recall1000"])
                   for ds in UNDER + OVER],
        ignore_index=True,
    )
    for gname, corp in (("under_1M", UNDER), ("over_1M", OVER)):
        for model in ("bm25", "dph"):
            sub = out_all[(out_all.dataset.isin(corp)) & (out_all.model == model)]
            cm = sub.groupby(["dataset", "arm"])[["ndcg10", "recall1000"]].mean().unstack("arm")
            for arm in ("POOL", "MEAN", "COOC", "LEX"):
                for met in ("ndcg10", "recall1000"):
                    got = float((cm[(met, "A")] - cm[(met, arm)]).mean())
                    ref = float(rg[(rg.group == gname) & (rg.base == model.upper()) & (rg.contrast == f"A - {arm}") & (rg.metric == met)].macro.iloc[0])
                    check(abs(got - ref) < 1e-9, f"TR_gates {gname} {model} CRVE-{arm} {met}: {got:+.4f} vs {ref:+.4f}")

    rg_clean = rg[rg.contrast.isin(["A - POOL", "A - MEAN", "A - COOC", "A - LEX"])].copy()
    rg_clean["contrast"] = rg_clean["contrast"].str.replace("A - ", "CRVE - ", regex=False)
    rg_clean["group"] = rg_clean["group"].map(GROUP_NAME)
    write("TR_gates", rg_clean[["group", "base", "contrast", "metric", "macro", "ci95_low", "ci95_high", "reading", "rel_pct"]],
          delta_cols=["macro", "ci95_low", "ci95_high"], pct_cols=["rel_pct"])

    # CPU gate time: CRVE (Gate 1 + Gate 2 over 200) vs POOL (Gate 2 over full store)
    five = ["fiqa", "quora", "bright_biology", "nq", "hotpotqa"]
    gt_rows = []
    for ds in five:
        pq = pd.read_parquet(f"{RES}/latency_cpu_onnx/latency_{ds}_base.parquet")
        crve = pq[pq.method == "crve_inram"]
        pool = pq[pq.method == "pool_inram"]
        gt_rows.append({
            "collection": NAME[ds],
            "dataset": ds,
            "crve_gate_ms": float((crve.gate1_ms + crve.gate2_ms).median()),
            "pool_gate_ms": float(pool.gate2_ms.median()),
        })
    gt = pd.DataFrame(gt_rows)
    write("TR_gate_time", gt, level_cols=["crve_gate_ms", "pool_gate_ms"])
    check(round(gt.crve_gate_ms.min(), 2) == 1.77 and round(gt.crve_gate_ms.max(), 2) == 2.43,
          f"TR_gate_time CRVE CPU gate range: {gt.crve_gate_ms.min():.2f}-{gt.crve_gate_ms.max():.2f} ms")
    check(round(gt.pool_gate_ms.min(), 2) == 2.45 and abs(gt.pool_gate_ms.max() - 8.00) < 0.01,
          f"TR_gate_time POOL CPU gate range: {gt.pool_gate_ms.min():.3f}-{gt.pool_gate_ms.max():.3f} ms")

    # Query provenance partition (Table R1.6)
    fq = pd.read_csv(f"{RES}/full_queries/queries.csv")
    held = fq[fq.role == "fresh"]
    check(len(held) == 30541 and held.dataset.nunique() == 11, f"TR_provenance held-out: {len(held)} queries, {held.dataset.nunique()} collections")
    prov = pd.DataFrame([
        {"subset": "Held-out (Table 3a)", "queries": 30541, "collections": 11,
         "information_used": "Text + BM25 (568 <1M exploratory runs, no parameters tuned)", "role_design": "Main evaluation (except post-hoc S2)"},
        {"subset": "Unseen-query sample", "queries": 1131, "collections": 9,
         "information_used": "Text + BM25 -> Labels", "role_design": "Check w=0.20; choose 2 Gate 1 channels"},
        {"subset": "New-collection sample", "queries": 853, "collections": 9,
         "information_used": "Text + BM25 -> Labels", "role_design": "Check K=5; choose 2 Gate 1 channels"},
        {"subset": "Weighting-test sample", "queries": 1000, "collections": 5,
         "information_used": "Text + BM25 -> Labels", "role_design": "Test weighting (kept flat); choose 2 Gate 1 channels"},
        {"subset": "Development (retained)", "queries": 99, "collections": 2,
         "information_used": "Text + Scores + Labels", "role_design": "Choose max, w, K (50 q); early runs (49 q)"},
        {"subset": "Excluded from paper", "queries": 994, "collections": 18,
         "information_used": "Text + Scores + Labels", "role_design": "Choose max, w, K (450 q); early runs (544 q)"},
    ])
    check(int(prov.iloc[:5].queries.sum()) == 33624, "TR_provenance evaluated subsets sum == 33,624")
    prov.to_csv(os.path.join(OUT, "TR_provenance.csv"), index=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    stage_S7_S8()
    stage_S9_S10()
    stage_gates_and_provenance()
    print("\nCROSS-CHECK FAILURES:" if issues else "\nall revision cross-checks passed", flush=True)
    for i in issues:
        print("  " + i)
    if issues:
        raise SystemExit(f"{len(issues)} cross-check(s) failed")


if __name__ == "__main__":
    main()
