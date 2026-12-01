"""Title-graph quota selection, protected-prefix ordering, and same-pool baselines."""

from __future__ import annotations

import collections
import numpy as np

from .evidence_chain_ordering import (
    TitleGraphIndex,
    deficit_gated_order,
    dual_chain_state,
    normalized_words,
    personalized_title_pagerank,
    preserve_quota_prefix,
)
from .passage_chain_assembly import fused_passage_scores

DEFAULT_GRAPH_POLICY = {
    "mode": "quota",
    "mix": 0.25,
    "restart": 0.3,
    "anchors": 3,
    "quota": 1,
    "joint_weight": 0.0,
}

DEFAULT_ORDERING_POLICY = {
    "mode": "deficit",
    "drop": 2.984375,
    "high": None,
}

MAIN_METHODS = [
    "PG_Pointwise512",
    "MMR_PG_lambda08",
    "Simple_Title_Dedup_m1",
    "Simple_Title_Dedup_m2",
    "Fixed_Anchor_Quota_NoGraph",
    "Coverage_Greedy_NoGraph",
    "InPool_PPR_NoQuota",
    "BEVERS_PathProduct_NoQuota",
    "PG_GraphPointwise",
    "PG_GraphQuotaTop10",
]

AUXILIARY_CONTROLS = [
    "Fused_Pointwise_NoGraph",
    "AnchorOnly_NoGraph",
    "GraphQuota_PreTop10",
    "Factorial_GraphScore_SemanticQuota",
]

STOPWORDS = set(
    "a an the of in on at by for to and or is was were be been being who what when where "
    "which how whose whom did does do are it its as from with than that this these those "
    "both first last more less most least had has have why also into between before after".split()
)


def links_for(edges: dict) -> dict:
    out = {}
    for anchor, targets in edges.items():
        for edge in targets:
            out.setdefault(edge["target"], []).append(
                {"anchor": anchor, "strength": edge["weight"]}
            )
    return out


def build_graph_context(
    query: str,
    corp: list,
    pool: list[int],
    single: dict,
    dense: dict,
    joint: list,
    index: TitleGraphIndex,
) -> dict:
    base = fused_passage_scores(pool, single, dense, {}, 0.5, 0.0)
    edges = index.pool_edges(pool, query)
    top = sorted(pool, key=lambda e: (-base[e], pool.index(e)))[:8]
    prior = {e: float(np.exp(4.0 * base[e])) if e in top else 0.0 for e in pool}
    ranks = {
        restart: personalized_title_pagerank(pool, edges, prior, restart=restart)[0]
        for restart in (0.15, 0.3)
    }
    js = {e: 0.0 for e in pool}
    for item in joint:
        e = item["incoming"]
        if e in js and item["anchor"] in pool:
            js[e] = max(js[e], float(1.0 / (1.0 + np.exp(-np.clip(item["score"], -30.0, 30.0)))))
    return {
        "query": query,
        "corp": corp,
        "pool": pool,
        "single": single,
        "base": base,
        "edges": edges,
        "links": links_for(edges),
        "ranks": ranks,
        "joint": js,
    }


def compute_graph_state(
    ctx: dict, cfg: dict, previous: list[int] | None = None, core: list[int] | None = None
):
    pool = ctx["pool"]
    rank = ctx["ranks"][cfg["restart"]]
    maximum = max(rank.values()) or 1.0
    scores = {
        e: (1.0 - cfg["mix"]) * ctx["base"][e]
        + cfg["mix"] * float(np.sqrt(rank[e] / maximum))
        + cfg["joint_weight"] * ctx["joint"][e]
        for e in pool
    }
    if cfg["mode"] == "pointwise":
        state = sorted(pool, key=lambda e: (-scores[e], pool.index(e)))[:20]
        trace = []
    else:
        state, trace = dual_chain_state(
            pool,
            scores,
            ctx["base"],
            ctx["edges"],
            ctx["corp"],
            ctx["query"],
            cfg["anchors"],
            cfg["quota"],
        )
        if cfg["mode"] == "corelocked_quota":
            prev_set = set(previous or [])
            core_set = set(core or [])
            locked = sorted(core_set & prev_set, key=lambda e: (-ctx["base"][e], pool.index(e)))
            state = (
                locked
                + [e for e in state if e not in locked]
                + [
                    e
                    for e in sorted(pool, key=lambda e: -scores[e])
                    if e not in set(state) | set(locked)
                ]
            )[:20]
    assert len(state) == 20 and len(set(state)) == 20 and set(state) <= set(pool)
    return state, scores, trace


def order_working_set(ctx: dict, state: list[int], scores: dict, order_cfg: dict) -> list[int]:
    if order_cfg["mode"] == "single":
        return sorted(state, key=lambda e: (-ctx["single"][e], ctx["pool"].index(e)))
    high = float("inf") if order_cfg["high"] is None else order_cfg["high"]
    drop = float("inf") if order_cfg["drop"] is None else order_cfg["drop"]
    return deficit_gated_order(state, ctx["single"], scores, ctx["links"], drop, high)[0]


def run_graphquota_top10(ctx: dict, cfg: dict | None = None, order_cfg: dict | None = None):
    cfg = cfg or DEFAULT_GRAPH_POLICY
    order_cfg = order_cfg or DEFAULT_ORDERING_POLICY
    state, sc, trace = compute_graph_state(ctx, cfg, [], [])
    pre = order_working_set(ctx, state, sc, order_cfg)
    protected = {e for z in trace for e in [z["anchor"], *z["children"]]}
    ids, audit = preserve_quota_prefix(pre, protected)
    return ids, sc, trace, pre, audit


def _stable_sort(pool: list[int], score: dict) -> list[int]:
    pos = {e: i for i, e in enumerate(pool)}
    return sorted(pool, key=lambda e: (-float(score[e]), pos[e]))


def _public_anchors(ctx: dict) -> list[int]:
    _, trace = dual_chain_state(
        ctx["pool"], ctx["base"], ctx["base"], {}, ctx["corp"], ctx["query"], 3, 1
    )
    return [z["anchor"] for z in trace]


def _dedup_title(order: list[int], corp: list, cap: int):
    counts = collections.Counter()
    out = []
    for e in order:
        title = " ".join(normalized_words(corp[e]["title"]))
        if counts[title] < cap:
            out.append(e)
            counts[title] += 1
        if len(out) == 20:
            break
    relaxed = 0
    if len(out) < 20:
        for e in order:
            if e not in out:
                out.append(e)
                relaxed += 1
            if len(out) == 20:
                break
    return out, relaxed


def _semantic_quota(ctx: dict, sim: np.ndarray, score: dict, drop: float = 2.984375) -> list[int]:
    pool = ctx["pool"]
    pos = {e: i for i, e in enumerate(pool)}
    anchors = _public_anchors(ctx)
    ids = anchors.copy()
    trace = []
    for anchor in anchors:
        candidates = [
            e
            for e in pool
            if ctx["corp"][e]["title"] != ctx["corp"][anchor]["title"] and e not in ids
        ]
        aff = np.asarray([float(sim[pos[anchor], pos[e]]) for e in candidates])
        aff = (aff - aff.min()) / max(float(aff.max() - aff.min()), 1e-12)
        val = {e: 0.5 * float(aff[j]) + 0.5 * score[e] for j, e in enumerate(candidates)}
        child = _stable_sort(candidates, val)[0]
        ids.append(child)
        trace.append({"anchor": anchor, "children": [child]})
    ids = (ids + [e for e in _stable_sort(pool, score) if e not in ids])[:20]
    links = {z["children"][0]: [{"anchor": z["anchor"], "strength": 1.0}] for z in trace}
    ids, _ = deficit_gated_order(ids, ctx["single"], score, links, drop, float("inf"))
    protected = {e for z in trace for e in [z["anchor"], *z["children"]]}
    return preserve_quota_prefix(ids, protected)[0]


def assemble_method(method: str, ctx: dict, sim: np.ndarray | None = None, precomputed=None):
    pool = ctx["pool"]
    single = ctx["single"]
    corp = ctx["corp"]
    point = _stable_sort(pool, single)
    pos = {e: i for i, e in enumerate(pool)}

    if method == "PG_Pointwise512":
        return point[:20], {}
    if method.startswith("Simple_Title_Dedup_m"):
        ids, relaxed = _dedup_title(point, corp, int(method[-1]))
        return ids, {"cap_relaxed": relaxed}
    if method == "MMR_PG_lambda08":
        r = np.array([single[e] for e in pool])
        r = (r - r.min()) / max(1e-12, float(r.max() - r.min()))
        chosen = [int(r.argmax())]
        red = sim[:, chosen[0]].copy()
        mask = np.zeros(len(pool), dtype=bool)
        mask[chosen] = True
        while len(chosen) < 20:
            val = 0.8 * r - 0.2 * red
            val[mask] = -np.inf
            k = int(val.argmax())
            chosen.append(k)
            mask[k] = True
            red = np.maximum(red, sim[:, k])
        return [pool[k] for k in chosen], {}
    if method == "Coverage_Greedy_NoGraph":
        target = set(normalized_words(ctx["query"])) - STOPWORDS
        words = {e: (set(normalized_words(corp[e]["text"])) - STOPWORDS) & target for e in pool}
        ids = [point[0]]
        seen = words[ids[0]].copy()
        while len(ids) < 20:
            best = max(
                (e for e in pool if e not in ids),
                key=lambda e: (len(words[e] - seen), single[e], -pos[e]),
            )
            ids.append(best)
            seen |= words[best]
        return ids, {"query_units": len(target)}
    if method == "Fused_Pointwise_NoGraph":
        return _stable_sort(pool, ctx["base"])[:20], {}
    if method == "AnchorOnly_NoGraph":
        anchors = _public_anchors(ctx)
        return (anchors + [e for e in _stable_sort(pool, ctx["base"]) if e not in anchors])[:20], {}
    if method == "Fixed_Anchor_Quota_NoGraph":
        return _semantic_quota(ctx, sim, ctx["base"]), {}
    if method == "InPool_PPR_NoQuota":
        return _stable_sort(pool, ctx["ranks"][0.3])[:20], {}
    if method == "BEVERS_PathProduct_NoQuota":
        val = {e: 0.0 for e in pool}
        for anchor in _public_anchors(ctx):
            sa = float(1.0 / (1.0 + np.exp(-np.clip(single[anchor], -30.0, 30.0))))
            for z in ctx["edges"].get(anchor, []):
                e = z["target"]
                se = float(1.0 / (1.0 + np.exp(-np.clip(single[e], -30.0, 30.0))))
                val[e] = max(val[e], sa * se)
        return sorted(pool, key=lambda e: (-val[e], -single[e], pos[e]))[:20], {}

    full, score, trace, pre, audit = precomputed or run_graphquota_top10(ctx)
    if method == "PG_GraphPointwise":
        return _stable_sort(pool, score)[:20], {}
    if method == "PG_GraphQuotaTop10":
        return full, {"quota_trace": trace, "top10": audit}
    if method == "GraphQuota_PreTop10":
        return pre, {}
    if method == "Factorial_GraphScore_SemanticQuota":
        return _semantic_quota(ctx, sim, score), {}
    raise ValueError(f"Unknown assembly method: {method}")
