#!/usr/bin/env python3
"""Download and convert kg4sci/ProSearch (pinned HF revision) to BEIR layout for out-of-sample S2 validation.

  python scripts/prepare_prosearch.py                  # download from Hugging Face + convert + verify SHA-256
  python scripts/prepare_prosearch.py --convert-only   # convert already downloaded data/raw/prosearch_hf/

Writes data/raw/beir/pro_<domain>/ (corpus.jsonl, queries.jsonl, qrels/test.tsv) for the six ProSearch domains:
  cell_culture, electrochemistry, immunotechnology, inorganic_materials, organic_synthesis, polymer_materials.
Dataset names in the pipeline: beir_pro_<domain>.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

PROSEARCH_REPO = "kg4sci/ProSearch"
PROSEARCH_REVISION = "7f9d68bfa9744c3cea5c18460af72676b8e09cbb"
RAW = os.path.join(ROOT, "data", "raw")
HF_DIR = os.path.join(RAW, "prosearch_hf")
REF_PREPARE = os.path.join(ROOT, "results", "prosearch", "prepare.json")


def safe_id(raw) -> str:
    return str(raw).replace("/", "__").replace("\\", "__").replace(":", "_").replace(" ", "_")


def download() -> None:
    from huggingface_hub import snapshot_download

    os.makedirs(HF_DIR, exist_ok=True)
    snapshot_download(repo_id=PROSEARCH_REPO, repo_type="dataset", revision=PROSEARCH_REVISION, local_dir=HF_DIR)


def write_domain(name: str, docs, queries: dict, qrels: dict) -> dict:
    d = os.path.join(RAW, "beir", name)
    if os.path.exists(os.path.join(d, "corpus.jsonl")):
        raise SystemExit(f"{d} already holds a corpus; remove it first to reconvert")
    os.makedirs(os.path.join(d, "qrels"), exist_ok=True)
    ids, empty = set(), 0
    with open(os.path.join(d, "corpus.jsonl"), "w", encoding="utf-8") as f:
        for i, text in docs:
            i, text = safe_id(i), (text or "").strip()
            if i in ids:
                raise SystemExit(f"{name}: duplicate document id {i}")
            if not text:
                empty += 1
                continue
            ids.add(i)
            f.write(json.dumps({"_id": i, "title": "", "text": text}) + "\n")
    missing = {safe_id(x) for v in qrels.values() for x in v} - ids
    if missing:
        raise SystemExit(f"{name}: {len(missing)} judged documents missing from corpus")
    with open(os.path.join(d, "queries.jsonl"), "w", encoding="utf-8") as f:
        for q, text in queries.items():
            if not text:
                raise SystemExit(f"{name}: empty query {q}")
            f.write(json.dumps({"_id": str(q), "text": text}) + "\n")
    with open(os.path.join(d, "qrels", "test.tsv"), "w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for q in queries:
            for x, g in qrels[q].items():
                f.write(f"{q}\t{safe_id(x)}\t{g}\n")
    sha = {
        p: hashlib.sha256(open(os.path.join(d, p), "rb").read()).hexdigest()
        for p in ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")
    }
    return {
        "documents": len(ids),
        "empty_documents_skipped": empty,
        "queries": len(queries),
        "judged_pairs": sum(len(qrels[q]) for q in queries),
        "sha256": sha,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--convert-only", action="store_true", help="skip Hugging Face download and convert data/raw/prosearch_hf/")
    ap.add_argument("--out", default="results/runs/prosearch/prepare.json")
    a = ap.parse_args()

    if not a.convert_only:
        download()

    domains = sorted(glob.glob(os.path.join(HF_DIR, "*", "")))
    if not domains:
        raise SystemExit(f"no ProSearch domain folders found under {HF_DIR}")
    res = {}
    for d in domains:
        dom = os.path.basename(d.rstrip(os.sep))
        paras = json.load(open(os.path.join(d, "paragraphs.json"), encoding="utf-8"))
        qs = json.load(open(os.path.join(d, "queries_raw.json"), encoding="utf-8"))
        qrels = json.load(open(os.path.join(d, "qrels_stage1.json"), encoding="utf-8"))
        queries = {q: v["query"].strip() for q, v in qs.items() if any(g > 0 for g in qrels.get(q, {}).values())}
        res[f"pro_{dom}"] = write_domain(f"pro_{dom}", ((r["id"], r["paragraph"]) for r in paras), queries, qrels)
        res[f"pro_{dom}"]["queries_without_positive_dropped"] = len(qs) - len(queries)
        print(dom, res[f"pro_{dom}"]["documents"], res[f"pro_{dom}"]["queries"], flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)

    if os.path.exists(REF_PREPARE):
        ref = json.load(open(REF_PREPARE, encoding="utf-8"))
        for k, v in ref.items():
            if k not in res or res[k]["sha256"] != v["sha256"]:
                raise SystemExit(f"checksum mismatch on {k} against {REF_PREPARE}")
        print(f"verified SHA-256 of all {len(ref)} ProSearch domains against {REF_PREPARE}", flush=True)


if __name__ == "__main__":
    main()
