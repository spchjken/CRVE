"""Fast offline unit tests for crve.pipeline.inram (no Java, no GPU, no model download)."""

from __future__ import annotations

import numpy as np

from crve.pipeline import inram as IG
from crve.pipeline.gate1 import rrf


def _mock_gate2(terms, embeddings, chunk_lists):
    g = IG.Gate2.__new__(IG.Gate2)
    g.E = np.asarray(embeddings, dtype=np.float32)
    g.pos = {t: i for i, t in enumerate(terms)}
    lists = [np.asarray(x, dtype=np.int64) for x in chunk_lists]
    width = max(len(x) for x in lists)
    g.M = np.zeros((len(terms), width), dtype=np.int64)
    for i, x in enumerate(lists):
        g.M[i, : len(x)] = x
        g.M[i, len(x) :] = x[0]
    g.flat = np.concatenate(lists)
    g.offs = np.cumsum([0] + [len(x) for x in lists])[:-1]
    g.terms = np.array(terms, dtype=object)
    g.alpha = np.argsort(np.argsort(g.terms.astype(str)))
    return g


def test_top_by_orders_desc_score_then_asc_id():
    ids = np.array([5, 2, 7, 1, 3], dtype=np.int64)
    scores = np.array([0.5, 0.8, 0.8, 0.2, 0.8], dtype=np.float64)
    got_ids, got_scores = IG.top_by(ids, scores, 3)
    assert got_ids.tolist() == [2, 3, 7]
    assert np.allclose(got_scores, [0.8, 0.8, 0.8])


def test_gate2_rank_preserves_exact_shared_chunk_ties_by_gate1_order():
    # Terms 'beta' and 'alpha' share chunk 0 (highest cosine); Gate 1 rank must break the tie.
    emb = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=np.float32)
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    g = _mock_gate2(["alpha", "beta", "gamma"], emb, [[0, 2], [0], [1, 2]])
    q = np.array([1.0, 0.0], dtype=np.float32)
    assert g.rank(q, ["beta", "alpha", "missing", "gamma"], k=4) == ["beta", "alpha", "gamma", "missing"]


def test_gate2_whole_store_excludes_query_terms_and_breaks_ties_alphabetically():
    emb = np.array([[1.0, 0.0], [0.6, 0.8]], dtype=np.float32)
    g = _mock_gate2(["zebra", "apple", "mango"], emb, [[0], [0], [1]])
    q = np.array([1.0, 0.0], dtype=np.float32)
    # 'apple' and 'zebra' tie on chunk 0 -> alphabetical order puts 'apple' first.
    assert g.whole_store(q, excluded=set(), k=3) == ["apple", "zebra", "mango"]
    assert g.whole_store(q, excluded={"apple"}, k=2) == ["zebra", "mango"]


def test_gate1_fuse_matches_reference_rrf():
    g = IG.Gate1.__new__(IG.Gate1)
    g.vocab = ["a", "b", "c", "d", "e", "f"]
    g.V = len(g.vocab)
    a = np.array([2, 0, 4, 1], dtype=np.int64)
    b = np.array([4, 2, 5, 3], dtype=np.int64)
    got = [g.vocab[i] for i in g._fuse(a, b)]
    ref = rrf(
        {
            "PPMISidecar": [(g.vocab[i], 1.0) for i in a],
            "SparseLexicalContextProfiles": [(g.vocab[i], 1.0) for i in b],
        },
        top_l=IG.TOP_L,
    )
    assert got == ref
