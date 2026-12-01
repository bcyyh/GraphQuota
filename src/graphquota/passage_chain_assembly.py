"""Public-state passage packing, bridge initialization and chain ordering.

No evidence labels, answers, or evaluation files are accepted by this module.
The historical sentence pipeline is unchanged; these helpers are passage-only.
"""
import re
import unicodedata
from functools import lru_cache
import numpy as np


def words(text):
    return re.findall(r"[\w]+", unicodedata.normalize("NFKC", text).casefold())


@lru_cache(maxsize=65536)
def _normalized_phrase(text):
    return " " + " ".join(words(text)) + " "


def title_mentioned(title, text):
    phrase = _normalized_phrase(title)
    if len(phrase.replace(" ", "")) < 3:
        return False
    return phrase in _normalized_phrase(text)


def focused_anchor(query, anchor_title, anchor_text, candidate_title):
    """Prefer the public sentence that actually mentions the target title."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", anchor_text) if s.strip()]
    target = set(words(query + " " + candidate_title))
    if not sentences:
        return anchor_title
    ranked = sorted(
        enumerate(sentences),
        key=lambda z: (
            -int(title_mentioned(candidate_title, z[1])),
            -len(target & set(words(z[1]))),
            z[0],
        ),
    )
    return anchor_title + "\n" + ranked[0][1]


def joint_token_windows(
    tokenizer,
    query,
    candidate_text,
    anchor_text="",
    max_length=512,
    anchor_max_tokens=80,
    overlap=32,
):
    """Cover every candidate token, using extra windows only when necessary.

    Candidate token IDs are copied directly rather than decoded/re-tokenized.
    This guarantees candidate-token coverage across calls, not that arbitrarily
    long passages can fit in a single 512-token call. Query shortening is logged.
    """
    if max_length not in (384, 512):
        raise ValueError("Passage joint length must be 384 or 512")
    qfull = tokenizer.encode(query, add_special_tokens=False)
    qids = qfull[:96]
    candidate = tokenizer.encode(candidate_text, add_special_tokens=False)
    anchor = tokenizer.encode(anchor_text, add_special_tokens=False)[:anchor_max_tokens]
    special = tokenizer.num_special_tokens_to_add(pair=True)
    available = max_length - len(qids) - special
    if available < 16:
        raise ValueError("Insufficient candidate budget")
    # Shrink the anchor first if this lets the entire candidate fit once.
    if len(candidate) <= available:
        anchor = anchor[: max(0, min(len(anchor), available - len(candidate)))]
    else:
        # Long candidates need several windows anyway: retain their bridge in
        # every window instead of silently dropping the anchor to gain space.
        anchor = anchor[: max(0, available - 16)]
    capacity = available - len(anchor)
    if capacity <= 0:
        raise ValueError("Candidate budget exhausted")
    stride = max(1, capacity - min(overlap, capacity // 4))
    starts = [0] if len(candidate) <= capacity else list(range(0, len(candidate), stride))
    result = []
    covered = np.zeros(len(candidate), bool)
    for start in starts:
        end = min(start + capacity, len(candidate))
        if start >= len(candidate) and candidate:
            break
        pair = tokenizer.prepare_for_model(
            qids,
            anchor + candidate[start:end],
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=True,
        )
        assert len(pair["input_ids"]) <= max_length
        covered[start:end] = True
        result.append(
            dict(
                encoded=pair,
                candidate_start=start,
                candidate_end=end,
                candidate_total=len(candidate),
                anchor_tokens=len(anchor),
                query_tokens=len(qids),
                query_tokens_original=len(qfull),
            )
        )
        if end == len(candidate):
            break
    assert result and bool(covered.all()), "Candidate token coverage failed"
    return result


def percentile_scores(values):
    values = np.asarray(values, np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite score")
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values), np.float32)
    result[order] = np.linspace(0, 1, len(values))
    return result


def public_bridge_edges(pool, anchor_ids, corpus, query=""):
    """Resolve literal, boundary-aware public title mentions into provenance."""
    result = {}
    for incoming in pool:
        title = corpus[incoming]["title"]
        matches = []
        for rank, anchor in enumerate(anchor_ids):
            if anchor == incoming or corpus[anchor]["title"] == title:
                continue
            if title_mentioned(title, corpus[anchor]["text"]):
                matches.append(
                    {
                        "anchor": int(anchor),
                        "incoming": int(incoming),
                        "strength": 1.0 / (1.0 + rank / 4.0),
                    }
                )
        if matches:
            result[incoming] = matches
    return result


def fused_passage_scores(pool, single, dense, edges, dense_weight=0.5, bridge_bonus=0.5):
    if not 0 <= dense_weight <= 1 or bridge_bonus < 0:
        raise ValueError("Invalid fusion coefficients")
    sr = percentile_scores([single[e] for e in pool])
    dr = percentile_scores([dense[e] for e in pool])
    return {
        e: float(
            (1 - dense_weight) * sr[i]
            + dense_weight * dr[i]
            + bridge_bonus * max((x["strength"] for x in edges.get(e, [])), default=0)
        )
        for i, e in enumerate(pool)
    }


def bridge_initial_state(pool, base_scores, edges, bridge_slots=4, bridge_scores=None):
    """Retain high relevance anchors and reserve explicit complementary slots."""
    if len(pool) != 200 or len(set(pool)) != 200 or not 0 <= bridge_slots <= 8:
        raise ValueError("Expected C200 and 0..8 bridge slots")
    base = sorted(pool, key=lambda e: (-base_scores[e], pool.index(e)))
    state = base[: 20 - bridge_slots]
    priority = base_scores if bridge_scores is None else bridge_scores
    available = [
        e
        for e in sorted(base, key=lambda e: (-priority[e], pool.index(e)))
        if e not in state and any(x["anchor"] in state for x in edges.get(e, []))
    ]
    state.extend(available[:bridge_slots])
    state.extend(e for e in base if e not in state)
    state = state[:20]
    assert len(set(state)) == 20 and set(state) <= set(pool)
    return state


def chain_interleaved_order(state, anchor_scores, chain_scores, edges, swaps=()):
    """Order an unchanged S20 by anchor/bridge pairs rather than low single logits."""
    if len(state) != 20 or len(set(state)) != 20:
        raise ValueError("Expected unique S20")
    present = set(state)
    links = {
        int(e): [dict(x) for x in xx if x["anchor"] in present]
        for e, xx in edges.items()
        if e in present
    }
    for sw in swaps:
        if sw and sw.get("anchor") in present and sw["incoming"] in present:
            links.setdefault(sw["incoming"], []).insert(
                0, dict(anchor=sw["anchor"], incoming=sw["incoming"], strength=1.0, executed=True)
            )
    main = sorted(state, key=lambda e: (-anchor_scores[e], state.index(e)))
    order = []

    def add(e):
        if e not in order:
            order.append(e)

    for anchor in main:
        if len(order) >= 4:
            break
        if anchor in order:
            continue
        add(anchor)
        candidates = [
            e
            for e, xx in links.items()
            if e not in order and any(x["anchor"] == anchor for x in xx)
        ]
        if candidates:
            add(max(candidates, key=lambda e: (chain_scores[e], -state.index(e))))
    for e in sorted(state, key=lambda e: (-chain_scores[e], state.index(e))):
        add(e)
    assert len(order) == 20 and set(order) == present
    return order
