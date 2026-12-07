"""Fast offline unit tests for crve.pipeline.fast_build (no Java, no GPU)."""

from __future__ import annotations

import math

import numpy as np

from crve.pipeline.fast_build import Incidence, ppmi_from_incidence


def test_ppmi_from_incidence_exact_values_and_tie_break():
    # 10 documents:
    # anchor 'x' in docs 0,1,2,3 (df=4)
    # pool 'b' in docs 0,1,2 (df=3, co-occurs 3 times with x)
    # pool 'a' in docs 0,1,2 (df=3, co-occurs 3 times with x -> exact tie with 'b', 'a' must precede 'b')
    # pool 'c' in doc 0 only (co-occurs 1 time -> dropped because cnt < 2)
    # pool 'x' itself (self-pair -> dropped)
    anchors = ["x"]
    pool = ["b", "a", "c", "x"]
    df_map = {"x": 4, "b": 3, "a": 3, "c": 1}
    inc_a, inc_p = Incidence(), Incidence()
    docs = [
        ([0], [0, 1, 2, 3]),
        ([0], [0, 1, 3]),
        ([0], [0, 1, 3]),
        ([0], [3]),
    ]
    for a_cols, p_cols in docs:
        inc_a.add(a_cols)
        inc_p.add(p_cols)

    a_ix, p_ix, scores = ppmi_from_incidence(inc_a.arrays(), inc_p.arrays(), anchors, pool, df_map, num_docs=10)
    assert a_ix.tolist() == [0, 0]
    assert [pool[j] for j in p_ix.tolist()] == ["a", "b"]
    expected = math.log((10 * 3) / (4 * 3))
    assert np.allclose(scores, [expected, expected], atol=1e-15)
