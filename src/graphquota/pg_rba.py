"""Public-only PG-RBA interface from context_dense to the fixed MER pool.

No encoders, learned weights, or evidence labels are used here. The disabled
path preserves the historical raw dot products, tie breaks and merge order.
"""
from dataclasses import dataclass
import copy
import math
import unicodedata
import numpy as np


@dataclass(frozen=True)
class PGRBAConfig:
    use_residual_probe: bool = False
    use_dynamic_quota: bool = False
    use_complementary_merge: bool = False
    alpha: float = 0.4
    beta: float = 0.35
    coverage_top_k: int = 5
    gamma: float = 0.90
    provenance_tau: float = 10.0
    per_page_max: int = 8
    redundancy_lambda: float = 0.25
    primary_reserve: int = 160
    disable_probe_in_stage1: bool = False
    allow_inpool_page_sents: bool = False

    def __post_init__(self):
        for name in ("alpha", "beta", "gamma", "provenance_tau", "redundancy_lambda"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(name + " must be finite")
        if not 0 <= self.alpha <= 1 or not 0 <= self.beta <= 1:
            raise ValueError("alpha/beta must be in [0,1]")
        if not 0 < self.gamma <= 1 or self.provenance_tau <= 0 or self.redundancy_lambda < 0:
            raise ValueError("Invalid decay or redundancy coefficient")
        if not 1 <= self.coverage_top_k <= 20 or not 1 <= self.per_page_max <= 80:
            raise ValueError("Invalid coverage or page cap")
        if not 20 <= self.primary_reserve <= 200:
            raise ValueError("primary_reserve must be in [20,200]")


def add_pg_rba_arguments(parser):
    for name in (
        "use_residual_probe",
        "use_dynamic_quota",
        "use_complementary_merge",
        "disable_probe_in_stage1",
        "allow_inpool_page_sents",
    ):
        parser.add_argument("--" + name, action="store_true")
    for name, default, kind in (
        ("alpha", 0.4, float),
        ("beta", 0.35, float),
        ("coverage_top_k", 5, int),
        ("gamma", 0.90, float),
        ("provenance_tau", 10.0, float),
        ("per_page_max", 8, int),
        ("redundancy_lambda", 0.25, float),
        ("primary_reserve", 160, int),
    ):
        parser.add_argument("--" + name, type=kind, default=default)


def config_from_args(args):
    return PGRBAConfig(**{name: getattr(args, name) for name in PGRBAConfig.__dataclass_fields__})


def normalize(vectors):
    values = np.asarray(vectors, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite dense vector")
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def normalized_title(text):
    return "".join(unicodedata.normalize("NFKC", text).replace("_", " ").split())


def include_inpool_page_matches(rows, traces, records, title_pids):
    """Restore public literal matches on represented pages; never consult gold."""
    result = copy.deepcopy(traces)
    for row, trace in zip(rows, result):
        if row["id"] != trace["id"]:
            raise ValueError("Public row/match alignment mismatch")
        views = [normalized_title(row["query"])] + [
            normalized_title(records[str(e)]["text"]) for e in row["state"]
        ]
        pages = {records[str(e)]["evidence_id"].rsplit("::", 1)[0] for e in row["pool"]}
        for title in sorted(pages):
            name = normalized_title(title)
            if sum(c.isalnum() for c in name) < 2:
                continue
            for pos, text in enumerate(views):
                offset = text.find(name)
                if offset < 0:
                    continue
                for pid in title_pids.get(title, []):
                    key = [pos, -len(name), offset, name, pid]
                    old = trace["priorities"].get(str(pid))
                    trace["priorities"][str(pid)] = min(old, key) if old else key
        trace["context_candidates"] = sorted(
            map(int, trace["priorities"]), key=lambda p: trace["priorities"][str(p)]
        )
        trace["query_candidates"] = [
            p for p in trace["context_candidates"] if trace["priorities"][str(p)][0] == 0
        ]
    return result


def residual_probe(query, coverage, bridge, alpha=0.4, beta=0.35):
    q, cov, b = normalize(query), normalize(coverage), normalize(bridge)
    residual = q - alpha * float(q @ cov) * cov
    if np.linalg.norm(residual) < 1e-12:
        residual = q
    deflated = normalize(residual)
    probe = (1 - beta) * deflated + beta * b
    return normalize(probe) if np.linalg.norm(probe) >= 1e-12 else deflated


def validate_pool(state, original):
    if len(state) != 20 or len(set(state)) != 20:
        raise ValueError("S20 must contain exactly 20 distinct sentence IDs")
    if len(original) != 200 or len(set(original)) != 200 or not set(state) <= set(original):
        raise ValueError("Original C200 must contain 200 distinct IDs including S20")


def legacy_merge(state, original, branch):
    validate_pool(state, original)
    pool, seen = list(state), set(state)
    for evidence in list(branch) + list(original):
        if evidence not in seen:
            pool.append(evidence)
            seen.add(evidence)
        if len(pool) == 200:
            break
    return pool


def complementary_merge(state, original, branch, merge_scores, primary_reserve=160):
    """Protect S20 and 160 original slots; admit at most 40 scored extensions.

    Unused extension slots refill from the original pool. Its existing ordering
    remains unchanged. This specifically limits displacement of original gold.
    """
    validate_pool(state, original)
    if not 20 <= primary_reserve <= 200:
        raise ValueError("Invalid primary reserve")
    primary = legacy_merge(state, original, [])[:primary_reserve]
    seen = set(primary)
    fresh = sorted(set(branch) - set(original), key=lambda e: (-merge_scores[e], e))
    pool = primary + fresh[: 200 - primary_reserve]
    seen.update(pool)
    for evidence in original:
        if len(pool) == 200:
            break
        if evidence not in seen:
            pool.append(evidence)
            seen.add(evidence)
    assert len(pool) == len(seen) == 200 and set(state) <= seen
    return pool


def context_dense(
    query,
    state,
    original_pool,
    provenance,
    page_vectors,
    page_sentences,
    sentence_vectors,
    evidence_ids,
    config=PGRBAConfig(),
    ranker_scores=None,
):
    """Select pages/sentences and merge, without access to any gold labels.

    provenance[page_id] lists every triggering view: 0=claim, 1..20=S20
    position+1. ranker_scores maps S20 IDs to original boundary-ranker logits.
    Without scores the caller explicitly uses S20's saved ordering as rank.
    B considers ALL matched pages; it does not inherit the top-20 page cutoff.
    """
    validate_pool(state, original_pool)
    cfg = config
    state_position = {e: i for i, e in enumerate(state)}
    order = (
        sorted(state, key=lambda e: (-ranker_scores[e], state_position[e]))
        if ranker_scores is not None
        else list(state)
    )
    ranks = {e: i for i, e in enumerate(order)}
    needed = cfg.use_residual_probe or cfg.use_dynamic_quota or cfg.use_complementary_merge
    if needed:
        q = normalize(query)
        state_vectors = normalize(sentence_vectors[list(state)])
        coverage = normalize(
            np.mean(normalize(sentence_vectors[order[: cfg.coverage_top_k]]), axis=0)
        )
    values, probes, weights, bridge_ids = {}, {}, {}, {}
    ids = sorted(provenance)
    if not cfg.use_residual_probe or cfg.disable_probe_in_stage1:
        # Same batched BLAS operation as the original implementation.
        values = dict(zip(ids, map(float, page_vectors[ids] @ query))) if ids else {}
    for pid in ids:
        sources = provenance[pid]
        if not sources or any(pos < 0 or pos > 20 for pos in sources):
            raise ValueError("Each matched page needs valid public provenance")
        if 0 in sources:
            bridge, bridge_id, weight = q if needed else query, None, 1.0
        else:
            bridge_id = min((state[pos - 1] for pos in sources), key=lambda e: ranks[e])
            bridge = normalize(sentence_vectors[bridge_id]) if needed else None
            weight = 1.0 / (1.0 + (ranks[bridge_id] + 1) / cfg.provenance_tau)
        bridge_ids[pid], weights[pid] = bridge_id, weight
        if cfg.use_residual_probe:
            probes[pid] = residual_probe(q, coverage, bridge, cfg.alpha, cfg.beta)
            if not cfg.disable_probe_in_stage1:
                values[pid] = float(normalize(page_vectors[pid]) @ probes[pid])
    ordered = sorted(ids, key=lambda pid: (-values[pid], pid))
    considered = ordered if cfg.use_dynamic_quota else ordered[:20]
    rankings, candidates = {}, []
    for pid in considered:
        sids = list(page_sentences.get(pid, []))
        if cfg.allow_inpool_page_sents:
            existing = set(original_pool)
            sids = [e for e in sids if e not in existing]
        vecs = sentence_vectors[sids]
        if cfg.use_residual_probe:
            scores = normalize(vecs) @ probes[pid]
        else:
            scores = vecs @ query
        sort = sorted(range(len(sids)), key=lambda k: (-float(scores[k]), evidence_ids[sids[k]]))
        cap = cfg.per_page_max if cfg.use_dynamic_quota else 4
        chosen = sort[:cap]
        ids_here = [sids[k] for k in chosen]
        rankings[str(pid)] = {
            "ids": ids_here,
            "scores": [float(scores[k]) for k in chosen],
            "page_sentence_count": len(sids),
            "bridge_id": bridge_ids[pid],
            "provenance_weight": weights[pid],
        }
        cosines = (
            normalize(vecs[chosen]) @ (probes[pid] if cfg.use_residual_probe else q)
            if needed and chosen
            else []
        )
        for j, (evidence, cosine) in enumerate(zip(ids_here, cosines)):
            utility = weights[pid] * float(cosine) * cfg.gamma ** j
            candidates.append({"id": evidence, "page": pid, "rank": j + 1, "utility": utility})
    if cfg.use_dynamic_quota:
        candidates.sort(key=lambda c: (-c["utility"], c["page"], evidence_ids[c["id"]]))
        chosen, seen = [], set()
        for candidate in candidates:
            if candidate["id"] not in seen:
                chosen.append(candidate)
                seen.add(candidate["id"])
            if len(chosen) == 80:
                break
        branch = [c["id"] for c in chosen]
    else:
        groups = [rankings[str(pid)]["ids"] for pid in considered]
        branch = [g[j] for j in range(4) for g in groups if j < len(g)]
    assert len(branch) == len(set(branch)) <= 80
    utilities = {c["id"]: c["utility"] for c in candidates}
    merge_scores, redundancies = {}, {}
    if cfg.use_complementary_merge:
        for evidence, redundancy in zip(
            branch, normalize(sentence_vectors[branch]) @ state_vectors.T
        ):
            redundancies[evidence] = float(redundancy.max())
            merge_scores[evidence] = (
                utilities[evidence] - cfg.redundancy_lambda * redundancies[evidence]
            )
        pool = complementary_merge(state, original_pool, branch, merge_scores, cfg.primary_reserve)
    else:
        pool = legacy_merge(state, original_pool, branch)
    assert len(pool) == len(set(pool)) == 200 and set(state) <= set(pool)
    return {
        "pool": pool,
        "branch": branch,
        "selected_pages": considered,
        "page_scores": values,
        "rankings": rankings,
        "utilities": utilities,
        "merge_scores": merge_scores,
        "redundancies": redundancies,
        "rank_source": "boundary_ranker_logits" if ranker_scores is not None else "saved_S20_order",
        "new_candidate_ids": len(set(pool) - set(original_pool)),
    }
