"""In-memory CPU ONNX implementation of CRVE's two gates (<0.5 GiB RAM, 0 GPU at query time).

Produces the same candidates and selected terms as the reference implementation (33,623 of 33,624 evaluated queries
identical top-5; 1 tie-broken HotpotQA query with unchanged retrieval scores across all metrics):
- Gate 1: single query analysis; PPMI as per-anchor id/value arrays; BM25 over lexical profiles from per-term weight
  arrays read from the profile index (Terrier's formula); RRF on arrays.
- Gate 2: context store vectors in RAM; candidate chunk vectors taken as one sub-matrix, scoring each unique chunk once
  so exact ties are preserved.
- POOL (ablation): every verified term of the store scored in one matrix product.
- Encoder: pinned BAAI/bge-small-en-v1.5 (FP32) exported to ONNX and executed on CPU with ONNX Runtime (4 threads).
"""

from __future__ import annotations

import os
from collections import Counter

import numpy as np

from crve.pipeline import common as C

K1, B_LEN, K3, DEPTH, TOP_L, RRF_K, K = 1.2, 0.75, 8.0, 500, 200, 60, 5
ONNX_ROOT = "data/cache/onnx"
INPUTS = ("input_ids", "attention_mask", "token_type_ids")


def cls_module():
    """Pinned BGE-small-en-v1.5 (FP32) as a module returning the CLS hidden state, in eval mode."""
    import torch
    from transformers import AutoModel
    from crve.scoring.context_evidence import BGE_MODEL_NAME, BGE_REVISION

    class Cls(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                return_dict=False,
            )[0][:, 0, :]

    model = AutoModel.from_pretrained(BGE_MODEL_NAME, revision=BGE_REVISION, dtype=torch.float32)
    return Cls(model).eval()


def export_onnx(path: str, tokenizer) -> None:
    """Export the pinned BGE-small CLS module to an ONNX graph with dynamic sequence length."""
    import torch

    wrapper = cls_module()
    example = tokenizer("an example query", return_tensors="pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.onnx.export(
        wrapper,
        tuple(example[k] for k in INPUTS),
        tmp,
        input_names=list(INPUTS),
        output_names=["cls"],
        dynamic_axes={k: {1: "length"} for k in INPUTS},
        opset_version=17,
        dynamo=False,
    )
    os.replace(tmp, path)


class Encoder:
    """Query text to unit vector: same tokenizer and CLS pooling as encode_queries, run on CPU via ONNX Runtime."""

    def __init__(self, threads: int = 4, root: str = ONNX_ROOT):
        import onnxruntime as ort
        from transformers import AutoTokenizer
        from crve.scoring.context_evidence import BGE_MODEL_NAME, BGE_REVISION

        self.tok = AutoTokenizer.from_pretrained(BGE_MODEL_NAME, revision=BGE_REVISION)
        self.path = os.path.join(root, f"bge-small-en-v1.5_{BGE_REVISION[:12]}", "model.onnx")
        if not os.path.exists(self.path):
            export_onnx(self.path, self.tok)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(self.path, opts, providers=["CPUExecutionProvider"])

    def __call__(self, text: str) -> np.ndarray:
        inp = self.tok(text, return_tensors="np", truncation=True, max_length=128, padding=False)
        cls = self.session.run(None, {k: inp[k].astype(np.int64) for k in INPUTS})[0][0]
        return (cls / max(float(np.linalg.norm(cls)), 1e-12)).astype(np.float32)


def top_by(ids: np.ndarray, score: np.ndarray, k: int):
    """Return the k best of ids ordered by (score descending, id ascending); score is aligned with ids."""
    if len(ids) > k:
        kth = np.partition(-score, k - 1)[k - 1]
        sel = -score <= kth
        ids, score = ids[sel], score[sel]
    order = np.lexsort((ids, -score))[:k]
    return ids[order], score[order]


class Gate1:
    """In-memory two-channel Gate 1 (PPMI + BM25 over lexical profiles, fused with RRF k = 60)."""

    def __init__(self, ds: str, g1: dict, pt, idx, n_docs: int, ppmi_dir: str = C.GATE1_DIR, profiles_dir: str = C.GATE1_DIR):
        from crve.pipeline import assets as B
        from crve.pipeline import gate1 as G1
        from crve.selection.gate1_sidecars import Gate1SidecarManager
        from evaluation.baselines.pyterrier_qe import get_terrier_analyzer

        df, _, idf = B.lexicon_maps(idx, n_docs)
        terms_pool = G1.pool(ds)
        ppmi = Gate1SidecarManager(cache_dir=ppmi_dir, config=g1, disallow_rebuild=True).build_or_load_bounded_ppmi_sidecar(
            ds, idx, terms_pool, num_docs=n_docs, top_m=600
        )["anchor_ppmi"]
        lex = Gate1SidecarManager(cache_dir=profiles_dir, config=g1, disallow_rebuild=True).build_or_load_sparse_lexical_sidecar(
            ds, terms_pool, num_docs=n_docs
        )
        self.an = get_terrier_analyzer()
        pool_set = set(terms_pool)

        ix = pt.IndexFactory.of(os.path.abspath(lex["index_path"]))
        st = ix.getCollectionStatistics()
        self.N, avgdl = st.getNumberOfDocuments(), st.getAverageDocumentLength()
        inv, meta, doci = ix.getInvertedIndex(), ix.getMetaIndex(), ix.getDocumentIndex()
        docnos = [str(meta.getItem("docno", i)) for i in range(self.N)]
        norm = K1 * ((1 - B_LEN) + B_LEN * np.array([doci.getDocumentLength(i) for i in range(self.N)], dtype=np.float64) / avgdl)
        self.postings = {}
        for entry in ix.getLexicon():
            term, le = str(entry.getKey()), entry.getValue()
            d = le.getDocumentFrequency()
            ids, tfs = np.empty(d, dtype=np.int64), np.empty(d, dtype=np.float64)
            ip = inv.getPostings(le)
            eol, i = ip.EOL, 0
            while ip.next() != eol:
                ids[i], tfs[i] = ip.getId(), ip.getFrequency()
                i += 1
            self.postings[term] = (ids, np.log2((self.N - d + 0.5) / (d + 0.5)) * (K1 + 1) * tfs / (norm[ids] + tfs))

        # Single integer id space sorted by Python string order so sorting by id matches sorting by term.
        self.vocab = sorted(pool_set | set(docnos) | {c for lst in ppmi.values() for c, _ in lst})
        self.vid = {t: i for i, t in enumerate(self.vocab)}
        self.V = len(self.vocab)
        self.in_pool = np.array([t in pool_set for t in self.vocab])
        self.doc_vid = np.array([self.vid[t] for t in docnos], dtype=np.int64)
        self.ppmi = {
            a: (
                np.fromiter((self.vid[c] for c, _ in lst), dtype=np.int64, count=len(lst)),
                np.fromiter((v for _, v in lst), dtype=np.float64, count=len(lst)),
            )
            for a, lst in ppmi.items()
        }
        max_idf = max(idf.values()) if idf else 1.0
        self.anchor_w = {}
        for a in self.ppmi:
            a_df = df.get(a, 0)
            if a_df < 2 or (a_df / max(n_docs, 1)) > 0.12:
                continue
            self.anchor_w[a] = max(idf.get(a, 0.0) / max(max_idf, 1e-6), 0.01)
        self.stemmer = pt.java.autoclass("org.terrier.terms.PorterStemmer")(None)
        self.stop = pt.java.autoclass("org.terrier.terms.Stopwords")(None)
        self.cache = {}
        self.terms_pool = terms_pool

    def nbytes(self) -> int:
        return sum(a.nbytes + b.nbytes for a, b in self.postings.values()) + sum(a.nbytes + b.nbytes for a, b in self.ppmi.values())

    def _pipeline(self, t: str):
        if t not in self.cache:
            self.cache[t] = None if self.stop.isStopword(t) else str(self.stemmer.stem(t))
        return self.cache[t]

    def _ppmi(self, terms, excl: np.ndarray) -> np.ndarray:
        scores, hit = np.zeros(self.V), np.zeros(self.V, dtype=bool)
        for a in list(set(terms)):
            w = self.anchor_w.get(a)
            if w is None:
                continue
            row = self.ppmi[a]
            scores[row[0]] += w * row[1]
            hit[row[0]] = True
        hit[excl] = False
        ids = np.flatnonzero(hit)
        ids, _ = top_by(ids, scores[ids], DEPTH)
        return ids[self.in_pool[ids]]

    def _query_entries(self, terms):
        """(stem, weight) as Terrier 5.11 builds them: distinct tokens in first-appearance order, stopwords dropped,
        then ApplyTermPipeline's merge of adjacent entries with the same stem."""
        out, prev = [], None
        for t, c in Counter(terms).items():
            stem = self._pipeline(t)
            if stem is None:
                continue
            e = [stem, float(c)]
            if prev is not None and prev[0] == stem:
                prev[1] += e[1]
            else:
                out.append(e)
            prev = e
        return out

    def _lexical(self, terms, excl: np.ndarray) -> np.ndarray:
        entries = self._query_entries(terms)
        if not entries:
            return np.empty(0, dtype=np.int64)
        m = max(c for _, c in entries)
        score, hit = np.zeros(self.N), np.zeros(self.N, dtype=bool)
        for stem, c in entries:
            p = self.postings.get(stem)
            if p is None:
                continue
            w = c / m
            score[p[0]] += p[1] * ((K3 + 1) * w / (K3 + w))
            hit[p[0]] = True
        d = np.flatnonzero(hit)
        d, sc = top_by(d, score[d], DEPTH)
        ids = self.doc_vid[d]
        keep = self.in_pool[ids] & ~np.isin(ids, excl)
        ids, sc = ids[keep], sc[keep]
        return ids[np.lexsort((ids, -sc))]

    def _fuse(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        score, best = np.zeros(self.V), np.full(self.V, 10**9)
        for ids in (a, b):
            r = np.arange(1, len(ids) + 1)
            score[ids] += 1.0 / (RRF_K + r)
            best[ids] = np.minimum(best[ids], r)
        u = np.union1d(a, b)
        return u[np.lexsort((u, best[u], -score[u]))[:TOP_L]]

    def __call__(self, question: str):
        """Return (analysed query terms, fused candidate list)."""
        terms, surfs = self.an.analyze(question)
        if not terms:
            return terms, []
        excl = np.array([self.vid[t] for t in set(terms) | {str(s).lower() for s in surfs} if t in self.vid], dtype=np.int64)
        return terms, [self.vocab[i] for i in self._fuse(self._ppmi(terms, excl), self._lexical(terms, excl))]


class Gate2:
    """In-memory CPU Gate 2 (maximum cosine over stored chunk embeddings)."""

    def __init__(self, ds: str, store: str = C.SIDECAR_DIR):
        from crve.selection.gate2_sidecar import ContextSidecar

        sc = ContextSidecar(os.path.join(store, ds), verify_checksums=True)
        self.E = np.asarray(sc.embeddings, dtype=np.float32)
        meta = sc._term_lookup
        terms = [t for t, m in meta.items() if m["status"] == "VERIFIED" and m["sample_n"] > 0]
        self.pos = {t: i for i, t in enumerate(terms)}
        lists = [np.asarray(meta[t]["chunk_indices"], dtype=np.int64) for t in terms]
        width = max(len(x) for x in lists)
        # One row of chunk indices per term; short rows repeat their first index, leaving the maximum unchanged.
        self.M = np.zeros((len(terms), width), dtype=np.int64)
        for i, x in enumerate(lists):
            self.M[i, : len(x)] = x
            self.M[i, len(x) :] = x[0]
        self.flat = np.concatenate(lists)
        self.offs = np.cumsum([0] + [len(x) for x in lists])[:-1]
        self.terms = np.array(terms, dtype=object)
        self.alpha = np.argsort(np.argsort(self.terms.astype(str)))

    def nbytes(self) -> int:
        return self.E.nbytes + self.M.nbytes + self.flat.nbytes + self.offs.nbytes

    def rank(self, v: np.ndarray, cands: list, k: int = K) -> list:
        """Top k of cands: score descending, terms without stored chunks last, ties broken by Gate 1 rank."""
        rows = np.fromiter((self.pos.get(t, -1) for t in cands), dtype=np.int64, count=len(cands))
        ok = rows >= 0
        scores = np.full(len(cands), -np.inf)
        if ok.any():
            scores[ok] = self._score_rows(v, rows[ok])
        return [cands[i] for i in np.argsort(-scores, kind="stable")[:k]]

    def _score_rows(self, v: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Best chunk similarity of the terms in these rows (each unique chunk scored once)."""
        sub = self.M[rows]
        uniq, back = np.unique(sub.ravel(), return_inverse=True)
        return np.clip(self.E[uniq] @ v, -1.0, 1.0)[back].reshape(sub.shape).max(axis=1)

    def _score_all(self, v: np.ndarray) -> np.ndarray:
        """Best chunk similarity of every verified term of the store."""
        return np.maximum.reduceat(np.clip(self.E @ v, -1.0, 1.0)[self.flat], self.offs)

    def whole_store(self, v: np.ndarray, excluded: set, k: int = K) -> list:
        """POOL ablation: top k over every verified term of the store, query terms excluded; ties alphabetical."""
        s = self._score_all(v)
        for t in excluded:
            i = self.pos.get(t)
            if i is not None:
                s[i] = -np.inf
        top, _ = top_by(np.arange(len(s)), s, max(64, k))
        head = top[np.lexsort((self.alpha[top], -s[top]))][:k]
        return self.terms[head].tolist()
