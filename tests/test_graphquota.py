"""Unit tests for GraphQuota title-graph indexing, quota assembly, and Top-10 prefix protection."""

import numpy as np

from graphquota import (
    AUXILIARY_CONTROLS,
    MAIN_METHODS,
    TitleGraphIndex,
    assemble_method,
    build_graph_context,
    preserve_quota_prefix,
    run_graphquota_top10,
)


def _make_synthetic_corpus_and_pool():
    corpus = []
    # Anchors and linked child passages
    corpus.append(
        {
            "id": "0",
            "title": "Alan Turing",
            "text": "Alan Turing worked at Bletchley Park during World War II.",
        }
    )
    corpus.append(
        {
            "id": "1",
            "title": "Bletchley Park",
            "text": "Bletchley Park was the central site for British codebreakers in Buckinghamshire.",
        }
    )
    corpus.append(
        {
            "id": "2",
            "title": "Buckinghamshire",
            "text": "Buckinghamshire is a ceremonial county in South East England.",
        }
    )
    corpus.append(
        {
            "id": "3",
            "title": "Enigma Machine",
            "text": "The Enigma Machine was deciphered by cryptanalysts at Bletchley Park.",
        }
    )
    for i in range(4, 210):
        corpus.append(
            {
                "id": str(i),
                "title": f"Distractor Topic {i}",
                "text": f"Generic encyclopedic passage number {i} with unrelated facts.",
            }
        )
    pool = list(range(200))
    rng = np.random.default_rng(42)
    single = {i: float(-0.05 * i) for i in pool}
    single[0] = 4.5
    single[3] = 3.8
    single[1] = 0.2  # Bridge passage with modest standalone score
    single[2] = -0.1
    dense = {i: float(0.8 - 0.003 * i) for i in pool}
    sim = np.eye(200, dtype=np.float32) + 0.05 * rng.random((200, 200), dtype=np.float32)
    sim = (sim + sim.T) * 0.5
    np.fill_diagonal(sim, 1.0)
    return corpus, pool, single, dense, sim


def test_preserve_quota_prefix_keeps_top2_and_membership():
    initial = list(range(20))
    protected = {0, 12, 15, 18}
    reordered, audit = preserve_quota_prefix(initial, protected)
    assert reordered[:2] == initial[:2]
    assert set(reordered) == set(initial)
    assert len(reordered) == 20
    assert protected <= set(reordered[:10])
    assert audit["changed"] is True


def test_graphquota_and_all_same_pool_baselines_preserve_invariants():
    corpus, pool, single, dense, sim = _make_synthetic_corpus_and_pool()
    index = TitleGraphIndex(corpus)
    query = "In which county was the site where Alan Turing deciphered the Enigma Machine located?"
    ctx = build_graph_context(query, corpus, pool, single, dense, [], index)
    full = run_graphquota_top10(ctx)
    ids, _, trace, pre, _ = full

    assert len(ids) == 20 and len(set(ids)) == 20 and set(ids) <= set(pool)
    assert set(ids) == set(pre)
    assert ids[:2] == pre[:2]
    protected = {e for z in trace for e in [z["anchor"], *z["children"]]}
    assert protected <= set(ids[:10])

    for method in MAIN_METHODS + AUXILIARY_CONTROLS:
        m_ids, _ = assemble_method(method, ctx, sim=sim, precomputed=full)
        assert len(m_ids) == 20 and len(set(m_ids)) == 20 and set(m_ids) <= set(pool), method
