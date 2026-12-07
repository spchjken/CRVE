"""Single-pass offline builder for CRVE: S2 context store, PPMI sidecar and lexical profiles in one corpus pass.

Produces identical outputs to the reference per-component builders (build_assets.py + build_sidecar.py):
- one pass over the corpus feeds S2 chunk selection, PPMI incidence matrices, and lexical profile reservoirs;
- text analysis runs inside the JVM (java/FastAnalyze.java), crossing JNI once per text;
- batched subword tokenization with automatic fallback for rare overlong chunks;
- PPMI co-occurrence counts via bounded-work sparse matrix products over anchor blocks;
- optional --random-seeds builds random context stores in the same corpus pass (for ProSearch validation);
- over 1M documents, --query-anchors restricts PPMI to the anchors of the evaluated queries (lower bound).
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import heapq
import json
import math
import os
import random
import re
import resource
import subprocess
import time
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from crve.pipeline import common as C
from crve.scoring.context_evidence import BGE_MODEL_NAME, BGE_REVISION

CAP, PROFILE_R, TOP_M = 20, 50, 600
BATCH_DOCS, BATCH_CHARS = 512, 1_000_000
BIG_CHARS, PIECE_CHARS = 4_000_000, 200_000
JAVA_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "java", "FastAnalyze.java")


def compile_helper(out_dir: str) -> str:
    jars = sorted(glob.glob(os.path.expanduser("~/.pyterrier/terrier-assemblies-*-jar-with-dependencies.jar")))
    if not jars:
        raise SystemExit("Terrier jar not found under ~/.pyterrier (run build_index.py first to download Terrier 5.11)")
    os.makedirs(out_dir, exist_ok=True)
    subprocess.check_call(["javac", "-nowarn", "-cp", jars[-1], "-d", out_dir, JAVA_SRC])
    return out_dir


class PackedOffsets:
    """Character offset mapping of one text as two int32 arrays (avoids Python tuple overhead on multi-MB texts)."""

    def __init__(self):
        from array import array

        self.a, self.b = array("i"), array("i")

    def __len__(self):
        return len(self.a)

    def __getitem__(self, i):
        return self.a[i], self.b[i]


class PieceTokenizer:
    """Tokenizer wrapper that processes texts longer than BIG_CHARS piece by piece on whitespace boundaries."""

    def __init__(self, tok):
        self.tok = tok

    def __call__(self, text, **kw):
        if not (kw.get("return_offsets_mapping") and isinstance(text, str) and len(text) > BIG_CHARS):
            return self.tok(text, **kw)
        space, off, start, n = re.compile(r"[ \t\r\n]"), PackedOffsets(), 0, len(text)
        while start < n:
            m = space.search(text, start + PIECE_CHARS)
            end = m.end() if m else n
            for s, e in self.tok(text[start:end], **kw)["offset_mapping"]:
                off.a.append(start + s)
                off.b.append(start + e)
            start = end
        return {"input_ids": range(len(off)), "offset_mapping": off}


class Worker:
    """Stateless per-batch document analyzer and canonical chunker."""

    def __init__(self, classes_dir: str, heap_mb: int):
        import pyterrier as pt

        C.pin_terrier()
        if not pt.java.started():
            pt.java.add_jar(classes_dir)
            pt.java.set_memory_limit(heap_mb)
            pt.java.init()
        self.fa = pt.java.autoclass("FastAnalyze")()
        from transformers import AutoTokenizer
        from crve.selection import gate2_contracts as G

        self.G = G
        self.tok = AutoTokenizer.from_pretrained(BGE_MODEL_NAME, revision=BGE_REVISION)

    def analyze(self, text: str) -> list:
        if not text or not text.strip():
            return []
        out = self.fa.analyze(text)
        return out[:-1].split("\n") if out else []

    def _spans(self, text, offsets):
        G = self.G
        target, maxs, snap = G.TARGET_CHUNK_SUBWORDS, G.MAX_CHUNK_SUBWORDS, G.SNAP_WINDOW
        n, start, spans = len(offsets), 0, []
        while start < n:
            over = False
            if n - start <= maxs:
                end = n
            else:
                tgt = start + target
                lo, hi = max(start + 1, tgt - snap), min(n, min(tgt + snap, start + maxs))
                punct, word = [], []
                for c in range(lo, hi + 1):
                    if G.is_whole_word_boundary(text, offsets, c):
                        s_c, e_c = offsets[c - 1]
                        key = (abs(c - tgt), -c, c)
                        (punct if text[s_c:e_c].endswith((".", "!", "?", "\n")) else word).append(key)
                snapped = min(punct)[2] if punct else (min(word)[2] if word else None)
                if snapped is None:
                    for c in range(lo - 1, start, -1):
                        if G.is_whole_word_boundary(text, offsets, c):
                            snapped = c
                            break
                if snapped is None:
                    snapped, over = min(n, start + maxs), True
                end = max(start + 1, snapped)
            spans.append((start, end, over))
            start = end
        return spans

    def chunk_batch(self, docs):
        live = [i for i, (_, t) in enumerate(docs) if t and t.strip()]
        out = [[] for _ in docs]
        if not live:
            return out
        kw = {"return_offsets_mapping": True, "add_special_tokens": False, "truncation": False}
        short = [i for i in live if len(docs[i][1]) <= BIG_CHARS]
        enc = dict(zip(short, self.tok([docs[i][1] for i in short], **kw)["offset_mapping"])) if short else {}
        pieces, pending = PieceTokenizer(self.tok), []
        for i in live:
            doc_id, text = docs[i]
            offsets = enc[i] if i in enc else pieces(text, **kw)["offset_mapping"]
            if not offsets:
                continue
            for k, (s, e, over) in enumerate(self._spans(text, offsets)):
                a, b = offsets[s][0], offsets[e - 1][1]
                pending.append((i, f"{doc_id}_c{k}", k, a, b, text[a:b], over))
        if not pending:
            return out
        lengths = []
        for k in range(0, len(pending), 4096):
            lengths += [len(x) for x in self.tok([p[5] for p in pending[k : k + 4096]], add_special_tokens=False)["input_ids"]]
        redo = {p[0] for p, n in zip(pending, lengths) if n > self.G.MAX_CHUNK_SUBWORDS}
        for (i, cid, k, a, b, text, over), n in zip(pending, lengths):
            if i not in redo:
                out[i].append((cid, k, a, b, n, text, over))
        for i in redo:
            doc_id, text = docs[i]
            out[i] = [
                (c.chunk_id, c.chunk_idx, c.char_start, c.char_end, c.tok_count, c.text, c.is_overlong_compound)
                for c in self.G.segment_document_canonical(doc_id=doc_id, doc_text=text, tokenizer=pieces)
            ]
        return out

    def process(self, docs, pool_set):
        chunks = self.chunk_batch(docs)
        result = []
        for (doc_id, text), cs in zip(docs, chunks):
            kept = []
            for c in cs:
                stems = self.analyze(c[5])
                matched = set(stems) & pool_set
                if matched:
                    kept.append((c, stems, matched))
            result.append((doc_id, self.analyze(text), kept))
        return result


_W = None
_POOL = None


def _init(classes_dir, pool_terms):
    global _W, _POOL
    _W, _POOL = Worker(classes_dir, 512), set(pool_terms)


def _run(docs):
    return _W.process(docs, _POOL)


def batches(stream):
    batch, chars = [], 0
    for doc_id, text in stream:
        batch.append((doc_id, text))
        chars += len(text or "")
        if len(batch) >= BATCH_DOCS or chars >= BATCH_CHARS:
            yield batch
            batch, chars = [], 0
    if batch:
        yield batch


def processed(stream, workers, classes_dir, pool_terms, local):
    if workers <= 0:
        pool_set = set(pool_terms)
        for b in batches(stream):
            yield from local.process(b, pool_set)
        return
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(classes_dir, pool_terms)) as p:
        flight = deque()
        for b in batches(stream):
            flight.append(p.apply_async(_run, (b,)))
            if len(flight) >= 2 * workers:
                yield from flight.popleft().get()
        while flight:
            yield from flight.popleft().get()


def ppmi_from_incidence(rows_a, rows_p, anchors, pool_list, df_map, num_docs, block_work=20_000_000):
    """Compute top-M PPMI co-occurrence lists from document-by-anchor and document-by-pool CSR incidence arrays."""
    from scipy import sparse

    def csr(ix, ptr, width):
        return sparse.csr_matrix((np.ones(len(ix), dtype=np.int32), ix, ptr), shape=(len(ptr) - 1, width))

    A = csr(*rows_a, len(anchors)).tocsc()
    P = csr(*rows_p, len(pool_list))
    work = np.asarray(A.T @ np.diff(rows_p[1]).astype(np.int64)).ravel()
    cum = np.concatenate([[0], np.cumsum(work)])
    pool_pos = {t: j for j, t in enumerate(pool_list)}
    pool_df = np.array([df_map.get(t, 0) for t in pool_list], dtype=np.int64)
    alpha = np.empty(len(pool_list), dtype=np.int64)
    alpha[sorted(range(len(pool_list)), key=lambda j: pool_list[j])] = np.arange(len(pool_list))
    out_a, out_p, out_s, start = [], [], [], 0
    while start < len(anchors):
        end = max(start + 1, int(np.searchsorted(cum, cum[start] + block_work, side="right")) - 1)
        C_blk = (A[:, start:end].T.tocsr() @ P).tocsr()
        for r in range(end - start):
            a = anchors[start + r]
            df_a = df_map.get(a, 0)
            lo, hi = C_blk.indptr[r], C_blk.indptr[r + 1]
            js, cnt = C_blk.indices[lo:hi], C_blk.data[lo:hi]
            keep = (cnt >= 2) & (pool_df[js] >= 1) & (js != pool_pos.get(a, -1))
            js, cnt = js[keep], cnt[keep]
            if df_a < 2 or not len(js):
                continue
            score = np.array([math.log((num_docs * c) / (df_a * d)) for c, d in zip(cnt.tolist(), pool_df[js].tolist())])
            positive = score > 0.0
            js, score = js[positive], score[positive]
            if not len(js):
                continue
            order = np.lexsort((alpha[js], -score))[:TOP_M]
            out_a.append(np.full(len(order), start + r, dtype=np.int32))
            out_p.append(js[order].astype(np.int32))
            out_s.append(score[order])
        del C_blk
        start = end
    empty = np.empty(0, dtype=np.int32)
    return (np.concatenate(out_a or [empty]), np.concatenate(out_p or [empty]), np.concatenate(out_s or [empty.astype(float)]))


def write_ppmi(mgr, path, anchors, pool_list, rows, meta):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    a_ix, p_ix, score = rows
    table = pa.Table.from_arrays(
        [
            pc.take(pa.array(anchors, type=pa.string()), pa.array(a_ix)),
            pc.take(pa.array(pool_list, type=pa.string()), pa.array(p_ix)),
            pa.array(score, type=pa.float64()),
        ],
        names=["anchor_term", "candidate_term", "score"],
    )
    table = table.replace_schema_metadata({b"sidecar_metadata": json.dumps(meta).encode("utf-8")})
    pq.write_table(table, path + ".tmp", compression="zstd")
    mgr._check_disk_footprint(path + ".tmp", max_mb=mgr.disk_caps.get("ppmi", 250.0))
    os.replace(path + ".tmp", path)


def rss_gib() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024**2, 2)
    except OSError:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2)


class Incidence:
    """Compact CSR builder using typed Python arrays."""

    def __init__(self):
        from array import array

        self.ix, self.ptr = array("i"), array("q", [0])

    def add(self, cols):
        self.ix.extend(cols)
        self.ptr.append(len(self.ix))

    def arrays(self):
        return np.frombuffer(self.ix, dtype=np.int32), np.frombuffer(self.ptr, dtype=np.int64)


class KnownLengths:
    """Tokenizer proxy answering single-text length checks from already recorded chunk token counts."""

    def __init__(self, tok, lengths):
        self.tok, self.lengths = tok, lengths

    def __call__(self, text, **kw):
        if isinstance(text, str) and kw == {"add_special_tokens": False} and text in self.lengths:
            return {"input_ids": range(self.lengths[text])}
        return self.tok(text, **kw)


def evaluated_query_anchors(ds: str) -> set:
    from crve.pipeline import assets as B

    return B.query_anchors(ds, C.queries(ds))


def all_query_anchors(ds: str) -> set:
    from crve.pipeline import assets as B
    from evaluation.benchmark_loader import BenchmarkLoader

    return B.query_anchors(ds, [str(q.get("query_id", q.get("qid", ""))) for q in BenchmarkLoader.load_queries(ds)[0]])


def build(ds: str, out: str, workers: int = 0, query_anchors: bool = False, random_seeds=(), all_queries: bool = False):
    """Build S2 context store, PPMI sidecar and lexical profiles in one corpus pass."""
    T, mark, mem = {}, [time.perf_counter()], {}

    def lap(name):
        mem[name] = rss_gib()
        print(ds, name, f"{time.perf_counter() - mark[0]:.1f}s rss {mem[name]} GiB", flush=True)
        T[name] = round(time.perf_counter() - mark[0], 2)
        mark[0] = time.perf_counter()

    classes = compile_helper(os.path.join(out, "classes"))
    local = Worker(classes, 2048)
    import torch
    from crve.pipeline import assets as B
    from crve.pipeline import gate1 as G1
    from crve.selection import gate2_sidecar
    from crve.selection.gate1_sidecars import (
        ANALYZER_VERSION,
        Gate1SidecarManager,
        compute_corpus_source_hash,
        compute_lexicon_semantic_hash,
        compute_pool_sha256,
    )
    from crve.selection.gate2_contracts import SourceChunkRef
    from evaluation.benchmark_loader import BenchmarkLoader

    g1 = G1.g1_with_seed(42)
    pt = B.init_terrier(g1)
    idx, n_docs = B.open_index(pt, ds)
    if n_docs > 1_000_000 and not (query_anchors or all_queries):
        raise SystemExit(f"{ds}: {n_docs} documents; use --query-anchors for collections over 1M documents")
    df_map = {str(e.getKey()): int(e.getValue().getDocumentFrequency()) for e in idx.getLexicon()}
    _, _, idf = B.lexicon_maps(idx, n_docs)
    terms_pool = G1.pool(ds)
    builder = gate2_sidecar.StreamingSidecarBuilder(
        dataset=ds, pool_path=C.pool_file(ds), output_dir=os.path.join(out, "S2"), compute_dtype="float16", seed=0, batch_size=64, capacity_b=CAP
    )
    assert (builder.model_name, builder.revision) == (BGE_MODEL_NAME, BGE_REVISION)
    rand = [
        gate2_sidecar.StreamingSidecarBuilder(
            dataset=ds,
            pool_path=C.pool_file(ds),
            output_dir=os.path.join(out, "random", f"s{s}"),
            compute_dtype="float16",
            seed=s,
            batch_size=64,
            capacity_b=CAP,
            corpus_sha256=builder.corpus_sha256,
        )
        for s in random_seeds
    ]
    s2_pool = builder.pool_set
    anchors = sorted(t for t, d in df_map.items() if d >= 2 and d / n_docs <= 0.12)
    subset = None
    if query_anchors or all_queries:
        lap("setup_before_anchors")
        subset = all_query_anchors(ds) if all_queries else evaluated_query_anchors(ds)
        anchors = [t for t in anchors if t in subset]
        lap("anchor_list")
    a_id = {t: i for i, t in enumerate(anchors)}
    pool_list = list(terms_pool)
    p_id = {t: j for j, t in enumerate(pool_list)}
    g1_pool = set(terms_pool)
    mgr = Gate1SidecarManager(cache_dir=os.path.join(out, "gate1"), config=g1)
    seed = mgr.config.get("sidecars", {}).get("lexical_profiles", {}).get("reservoir_seed", 42)
    rng, reservoirs, seen = random.Random(seed), defaultdict(list), defaultdict(int)
    pop = {t: 0 for t in s2_pool}
    heaps = {t: [] for t in s2_pool}
    inc_a, inc_p = Incidence(), Incidence()
    lap("setup")

    k = docs = 0
    for doc_id, terms, kept in processed(BenchmarkLoader.stream_corpus(ds), workers, classes, sorted(s2_pool), local):
        docs += 1
        if docs % 250_000 == 0:
            print(ds, f"{docs} docs {time.perf_counter() - mark[0]:.0f}s rss {rss_gib()} GiB", flush=True)
        for c, stems, matched in kept:
            idfd = float(np.add.reduce(np.array([idf.get(s, 0.0) for s in stems])) / len(stems))
            ref = SourceChunkRef(
                chunk_id=c[0], doc_id=doc_id, chunk_idx=c[1], char_start=c[2], char_end=c[3], tok_count=c[4], text=c[5], is_overlong_compound=c[6]
            )
            for t in matched:
                pop[t] += 1
                item = ((-idfd, -k), ref)
                h = heaps[t]
                if len(h) < CAP:
                    heapq.heappush(h, item)
                elif item[0] > h[0][0]:
                    heapq.heapreplace(h, item)
                for rb in rand:
                    rb.reservoirs[t].add(ref)
            k += 1
        doc_terms = set(terms)
        doc_pool_terms = doc_terms.intersection(g1_pool)
        if not doc_pool_terms:
            continue
        inc_a.add([a_id[t] for t in doc_terms if t in a_id])
        inc_p.add([p_id[t] for t in doc_pool_terms])
        positions = defaultdict(list)
        for i, tok in enumerate(terms):
            if tok in doc_pool_terms:
                positions[tok].append(i)
        n_terms = len(terms)
        for t in doc_pool_terms:
            res = reservoirs[t]
            for i in positions[t]:
                seen[t] += 1
                n = seen[t]
                if len(res) < PROFILE_R:
                    slot = None
                else:
                    slot = rng.randint(0, n - 1)
                    if slot >= PROFILE_R:
                        continue
                start, stop = max(0, i - 32), min(n_terms, i + 32)
                passage = " ".join(terms[start:i] + terms[i + 1 : stop])
                if slot is None:
                    res.append(passage)
                else:
                    res[slot] = passage
    lap("corpus_pass")

    lengths = {}
    for t in builder.pool_set:
        r = builder.reservoirs[t]
        r.population_N = pop[t]
        r.sample = [x for _, x in sorted(heaps[t], key=lambda y: y[0], reverse=True)]
        r.distinct_docs = {x.doc_id for x in r.sample}
        for x in r.sample:
            lengths[x.text] = x.tok_count
    builder._tokenizer = KnownLengths(local.tok, lengths)
    builder.documents_processed, builder.max_docs, builder.corpus_completed = docs, None, True
    man = builder.finalize_sidecar()
    T["s2_encode"] = round(man["encoding_time_seconds"], 2)
    builder._model = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    lap("s2_store")

    for rb in rand:
        rb._tokenizer = KnownLengths(local.tok, {x.text: x.tok_count for r in rb.reservoirs.values() for x in r.sample})
        rb.documents_processed, rb.max_docs, rb.corpus_completed = docs, None, True
        rb.finalize_sidecar()
        rb._model, rb.reservoirs = None, {}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if rand:
        lap("random_stores")

    docnos = list(terms_pool)
    texts = [" ".join(reservoirs[t]) if reservoirs.get(t) else t for t in docnos]
    lex_meta = {
        "dataset": ds,
        "pool_sha256": compute_pool_sha256(terms_pool),
        "corpus_source_hash": compute_corpus_source_hash(ds),
        "pool_size": len(terms_pool),
        "num_docs": n_docs,
        "analyzer_version": ANALYZER_VERSION,
        "passages_per_candidate": PROFILE_R,
        "reservoir_seed": seed,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    mgr._save_lexical_parquet(os.path.join(mgr.cache_dir, f"{ds}_lexical_profiles.parquet"), docnos, texts, lex_meta)
    aux = os.path.join(mgr.cache_dir, f"{ds}_lexical_profiles_idx")
    os.makedirs(aux, exist_ok=True)
    pt.IterDictIndexer(os.path.abspath(aux), overwrite=True).index({"docno": d, "text": t} for d, t in zip(docnos, texts))
    with open(os.path.join(aux, "sidecar_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(lex_meta, f)
    lap("lex_write_index")

    del heaps, builder, rand, reservoirs, lengths, texts
    local.tok = None
    gc.collect()
    rows = ppmi_from_incidence(inc_a.arrays(), inc_p.arrays(), anchors, pool_list, df_map, n_docs)
    meta = {
        "dataset": ds,
        "pool_sha256": compute_pool_sha256(terms_pool),
        "pool_size": len(terms_pool),
        "num_docs": n_docs,
        "analyzer_version": ANALYZER_VERSION,
        "top_m": TOP_M,
        "num_anchors": int(len(np.unique(rows[0]))),
        "corpus_source_hash": compute_corpus_source_hash(ds),
        "lexicon_semantic_hash": compute_lexicon_semantic_hash(idx),
    }
    if subset is not None:
        meta.update(
            {
                "anchor_subset_size": len(subset),
                "anchor_subset_eligible": len(anchors),
                "anchor_subset_sha256": hashlib.sha256("\n".join(sorted(subset)).encode()).hexdigest(),
            }
        )
    write_ppmi(mgr, os.path.join(mgr.cache_dir, f"{ds}_bounded_ppmi.parquet"), anchors, pool_list, rows, meta)
    lap("ppmi_score_write")
    T["total"] = round(sum(v for key, v in T.items() if key not in ("s2_encode", "anchor_list")), 2)
    return T, mem


def compare_outputs(ds: str, out: str, ref_s2: str, ref_ppmi: str, ref_lex: str | None = None) -> dict:
    """Compare single-pass outputs in `out` against reference S2 store, PPMI sidecar, and optional lexical profiles."""
    res = {}
    x, y = (pd.read_parquet(os.path.join(d, "term_references.parquet")).set_index("term") for d in (os.path.join(out, "S2"), ref_s2))
    res["s2_terms_with_different_chunks"] = (
        sum(list(x.chunk_ids[t]) != list(y.chunk_ids[t]) for t in y.index) if list(x.index) == list(y.index) else "term lists differ"
    )
    e1, e2 = (np.load(os.path.join(d, "chunk_embeddings.npy")) for d in (os.path.join(out, "S2"), ref_s2))
    res["s2_embeddings_identical"] = bool(e1.shape == e2.shape and np.array_equal(e1, e2))
    c1, c2 = (pd.read_parquet(os.path.join(d, "chunks.parquet")) for d in (os.path.join(out, "S2"), ref_s2))
    res["s2_chunk_table_identical"] = bool(c1.equals(c2))

    def _ppmi(path):
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        t = pq.read_table(path, columns=["anchor_term", "candidate_term", "score"]).combine_chunks()
        return t.take(pc.sort_indices(t, sort_keys=[("anchor_term", "ascending")]))

    p2 = _ppmi(ref_ppmi)
    p1 = _ppmi(os.path.join(out, "gate1", f"{ds}_bounded_ppmi.parquet"))
    res["ppmi_rows"] = p2.num_rows
    res["ppmi_identical"] = all(p1.column(c).combine_chunks().equals(p2.column(c).combine_chunks()) for c in p2.column_names)
    del p1, p2
    gc.collect()

    if ref_lex is not None:
        l1 = dict(pd.read_parquet(os.path.join(out, "gate1", f"{ds}_lexical_profiles.parquet"))[["docno", "text"]].values)
        l2 = dict(pd.read_parquet(ref_lex)[["docno", "text"]].values)
        res["lex_terms_with_different_profile"] = sum(l1.get(t) != v for t, v in l2.items()) + abs(len(l1) - len(l2))
    return res


def disk_mib(path: str) -> float:
    if os.path.isfile(path):
        return os.path.getsize(path) / 2**20
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs) / 2**20


def main():
    ap = argparse.ArgumentParser(description="Single-pass offline CRVE builder (S2 store + PPMI + lexical profiles).")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True, help="output directory (writes S2/ and gate1/)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--random-seeds", default="", help="comma-separated seeds of random context stores built in the same pass")
    ap.add_argument("--query-anchors", action="store_true", help="restrict PPMI to anchors of evaluated queries (required over 1M)")
    ap.add_argument("--all-query-anchors", action="store_true", help="restrict PPMI to anchors of all queries of the collection")
    ap.add_argument("--compare-stored", action="store_true", help="compare built S2 and PPMI against stored data/cache assets")
    ap.add_argument("--report", help="write timing and disk report to JSON")
    a = ap.parse_args()

    out = os.path.abspath(a.out)
    if a.compare_stored:
        res = compare_outputs(
            a.corpus,
            out,
            C.sidecar_dir(a.corpus),
            os.path.join(C.GATE1_DIR, f"{a.corpus}_bounded_ppmi.parquet"),
        )
        print(json.dumps(res, indent=2), flush=True)
        return

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false" if a.workers else "true")
    os.makedirs(out, exist_ok=True)
    seeds = [int(x) for x in a.random_seeds.split(",") if x.strip()]
    seconds, mem = build(a.corpus, out, a.workers, a.query_anchors, seeds, a.all_query_anchors)
    g = os.path.join(out, "gate1")
    disk = {
        "pool": disk_mib(C.pool_file(a.corpus)),
        "s2": disk_mib(os.path.join(out, "S2")),
        "ppmi": disk_mib(os.path.join(g, f"{a.corpus}_bounded_ppmi.parquet")),
        "lex": disk_mib(os.path.join(g, f"{a.corpus}_lexical_profiles.parquet"))
        + disk_mib(os.path.join(g, f"{a.corpus}_lexical_profiles_idx")),
    }
    report = {
        "corpus": a.corpus,
        "workers": a.workers,
        "random_seeds": seeds,
        "query_anchors_only": bool(a.query_anchors or a.all_query_anchors),
        "seconds": seconds,
        "rss_gib_after_step": mem,
        "peak_rss_gib_main": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2),
        "disk_mib": {k: round(v, 2) for k, v in disk.items()},
    }
    if a.report:
        os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
        with open(a.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)
