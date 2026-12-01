"""Label-free chain promotion and exact-title graph assembly under fixed budgets.

Every function consumes only public text, scores and executed action provenance.
An ordering change returns the same unique sentence/passage IDs as its input.
"""
import re
import unicodedata
from collections import defaultdict
import numpy as np


def normalized_words(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold().replace("_", " ")
    return re.findall(r"[^\W_]+", text, flags=re.UNICODE)


def phrase(text):
    return " " + " ".join(normalized_words(text)) + " "


def promote_sentence_chain(
    state, swaps, score_min=-float("inf"), gain_min=-float("inf"), max_swaps=2, anchor_required=True
):
    """Keep the original first two; insert whole supported chains into slots3..5.

    Unaccepted pairs do not consume an anchor-only slot. Remaining IDs preserve
    their original relative order. No sentence is added or deleted.
    """
    state = list(map(int, state))
    if len(state) != 20 or len(set(state)) != 20:
        raise ValueError("Expected unique S20")
    present = set(state)
    prefix = state[:2]
    accepted = []
    rejected = []
    candidates = sorted(
        [s for s in swaps if s and s.get("incoming") in present],
        key=lambda s: (-float(s.get("score", -float("inf"))), int(s["incoming"])),
    )
    for sw in candidates:
        incoming = int(sw["incoming"])
        anchor = sw.get("anchor")
        reason = None
        if len(accepted) >= max_swaps:
            reason = "promotion_count_cap"
        elif state.index(incoming) < 5:
            reason = "incoming_already_top5"
        elif float(sw.get("score", -float("inf"))) < score_min:
            reason = "score_gate"
        elif float(sw.get("joint_gain", -float("inf"))) < gain_min:
            reason = "joint_gain_gate"
        elif anchor_required and (anchor not in present or anchor == incoming):
            reason = "no_surviving_anchor"
        nodes = []
        if not reason:
            if anchor in present and anchor not in prefix:
                nodes.append(int(anchor))
            if incoming not in prefix and incoming not in nodes:
                nodes.append(incoming)
            if len(prefix) + len(nodes) > 5:
                reason = "whole_chain_does_not_fit_top5"
        if reason:
            rejected.append(dict(incoming=incoming, reason=reason))
        else:
            prefix.extend(nodes)
            accepted.append(incoming)
    order = prefix + [e for e in state if e not in prefix]
    assert len(order) == 20 and set(order) == present and order[:2] == state[:2]
    return order, dict(promoted=accepted, rejected=rejected, changed=order != state)


def promote_redundant_top5_chain(
    state,
    swaps,
    records,
    score_min=-float("inf"),
    gain_min=-float("inf"),
    max_swaps=2,
    anchor_required=True,
):
    """Use only duplicate-page slots4/5, preserving all unique Top5 pages.

    This implements the selective tail-slot alternative explicitly. Same-page
    duplicates are public structure, not a claim that their evidence is useless.
    Gold is never used to decide which action to promote.
    """
    from collections import Counter

    state = list(map(int, state))
    if len(state) != 20 or len(set(state)) != 20:
        raise ValueError("Expected unique S20")
    get = lambda e: records.get(e, records.get(str(e)))
    top = state[:5]
    promoted = []
    rejected = []
    moved = set()
    for sw in sorted(
        [s for s in swaps if s and s.get("incoming") in state],
        key=lambda s: (-float(s.get("score", -float("inf"))), int(s["incoming"])),
    ):
        incoming = int(sw["incoming"])
        anchor = sw.get("anchor")
        reason = None
        if len(promoted) >= max_swaps:
            reason = "promotion_count_cap"
        elif state.index(incoming) < 5 or incoming in top:
            reason = "incoming_already_top5"
        elif float(sw.get("score", -float("inf"))) < score_min:
            reason = "score_gate"
        elif float(sw.get("joint_gain", -float("inf"))) < gain_min:
            reason = "joint_gain_gate"
        elif anchor_required and (anchor not in state or anchor == incoming):
            reason = "no_surviving_anchor"
        if reason:
            rejected.append(dict(incoming=incoming, reason=reason))
            continue
        nodes = ([int(anchor)] if anchor in state and anchor not in top else []) + [incoming]
        count = Counter(get(e)["page"] for e in top)
        protected = set(top[:3]) | moved | ({anchor} if anchor in top else set())
        slots = []
        for slot in sorted([3, 4], key=lambda i: (float(get(top[i])["single"]), -i)):
            e = top[slot]
            page = get(e)["page"]
            if e not in protected and count[page] >= 2:
                slots.append(slot)
                count[page] -= 1
        if len(slots) < len(nodes):
            rejected.append(dict(incoming=incoming, reason="no_safe_duplicate_page_tail_slots"))
            continue
        for slot, e in zip(sorted(slots[: len(nodes)]), nodes):
            top[slot] = e
            moved.add(e)
        promoted.append(incoming)
    order = top + [e for e in state if e not in top]
    assert len(order) == 20 and set(order) == set(state) and order[:3] == state[:3]
    original_unique = {
        get(e)["page"]
        for e in state[:5]
        if sum(get(x)["page"] == get(e)["page"] for x in state[:5]) == 1
    }
    assert original_unique <= {get(e)["page"] for e in top}
    return order, dict(promoted=promoted, rejected=rejected, changed=order != state)


def deficit_gated_order(
    state,
    single,
    chain,
    links,
    drop_threshold,
    high_threshold,
    bridge_joint=None,
    joint_advantage=0.0,
):
    """Reserve slot2 for the second strong main passage unless a deficit is clear."""
    state = list(map(int, state))
    if len(state) != 20 or len(set(state)) != 20:
        raise ValueError("Expected unique S20")
    positions = {e: i for i, e in enumerate(state)}
    base = sorted(state, key=lambda e: (-single[e], positions[e]))
    present = set(state)
    connections = {
        int(e): [a for a in aa if a["anchor"] in present] for e, aa in links.items() if e in present
    }
    order = [base[0]]
    gap = float(single[base[0]] - single[base[1]])
    candidates = [
        e
        for e in state
        if e != base[0] and any(x["anchor"] == base[0] for x in connections.get(e, []))
    ]
    bridge = max(candidates, key=lambda e: (chain[e], -positions[e])) if candidates else None
    justified = bridge is not None and (
        bridge_joint is None
        or float(bridge_joint.get((base[0], bridge), -float("inf"))) - float(single[bridge])
        >= joint_advantage
    )
    retain_second = gap <= drop_threshold or single[base[1]] >= high_threshold or not justified
    order.append(base[1] if retain_second else bridge)
    for anchor in base[:2]:
        if anchor not in order:
            order.append(anchor)
        cc = [
            e
            for e in state
            if e not in order and any(x["anchor"] == anchor for x in connections.get(e, []))
        ]
        if cc and len(order) < 5:
            order.append(max(cc, key=lambda e: (chain[e], -positions[e])))
    for e in sorted(state, key=lambda e: (-chain[e], positions[e])):
        if e not in order:
            order.append(e)
    assert len(order) == 20 and set(order) == present
    return order, dict(single_gap12=gap, kept_second_single=bool(retain_second), bridge=bridge)


def preserve_quota_prefix(order, protected, limit=10, keep_prefix=2):
    """Latest legal insertion of quota nodes, preserving the existing Top-2."""
    order = list(map(int, order))
    protected = set(map(int, protected))
    if len(order) != 20 or len(set(order)) != 20 or not protected <= set(order):
        raise ValueError("Quota nodes must be members of the unique S20")
    if not 0 <= keep_prefix <= limit <= 20 or len(protected | set(order[:keep_prefix])) > limit:
        raise ValueError("Quota and mandatory main prefix cannot fit the boundary")
    for k in range(limit, keep_prefix - 1, -1):
        prefix = order[:k]
        missing = [e for e in order if e in protected and e not in prefix]
        if len(prefix) + len(missing) <= limit:
            break
    result = prefix + missing + [e for e in order if e not in set(prefix + missing)]
    assert result[:keep_prefix] == order[:keep_prefix] and set(result) == set(order)
    assert protected <= set(result[:limit])
    return (
        result,
        dict(
            kept_prefix=k,
            promoted=missing,
            changed=result != order,
            limit=limit,
            keep_prefix=keep_prefix,
        ),
    )


RELATION_WORDS = set(
    "director directed born birth mother father spouse wife husband composer composed country located location birthplace author wrote writer founded founder capital parent child son daughter president leader".split()
)
GENERIC_TITLES = set(
    "a an the one two three film films movie movies history person people list category english unknown".split()
)


class TitleGraphIndex:
    """Pre-index public exact-title mentions; only pool-induced edges are used.

    The standard-library regex fallback and optional Aho-Corasick backend use
    the same normalized word-boundary semantics. No LLM or external API calls.
    """

    def __init__(self, corpus):
        self.corpus = corpus
        self.by_title = defaultdict(list)
        for i, row in enumerate(corpus):
            title = " ".join(normalized_words(row["title"]))
            if len(title.replace(" ", "")) >= 3 and title not in GENERIC_TITLES:
                self.by_title[title].append(i)
        names = sorted(self.by_title, key=lambda s: (-len(s), s))
        self.adjacency = {}
        self.backend = "regex"
        try:
            import ahocorasick

            matcher = ahocorasick.Automaton()
            for title in names:
                matcher.add_word(" " + title + " ", title)
            matcher.make_automaton()
            self.backend = "aho_corasick"

            def matches(s):
                return {title for _, title in matcher.iter(s)}

        except ImportError:
            matcher = re.compile(
                r"(?=(" + "|".join(re.escape(" " + t + " ") for t in names) + r"))"
            )

            def matches(s):
                # A look-ahead alternation emits the longest matching title at
                # each start position. Retain every title-prefix as Aho does.
                found = set()
                for m in matcher.finditer(s):
                    words = m.group(1).split()
                    for stop in range(1, len(words) + 1):
                        title = " ".join(words[:stop])
                        if title in self.by_title:
                            found.add(title)
                return found

        for i, row in enumerate(corpus):
            # Titles themselves are not body links.
            text = row["text"]
            body = text.split("\n", 1)[1] if "\n" in text else text
            found = {}
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", body):
                normalized = phrase(sentence)
                relations = set(normalized_words(sentence)) & RELATION_WORDS
                for title in sorted(matches(normalized)):
                    for j in self.by_title[title]:
                        if j != i and corpus[j]["title"] != row["title"]:
                            found.setdefault(j, set()).update(relations)
            self.adjacency[i] = {j: sorted(rr) for j, rr in found.items()}

    def pool_edges(self, pool, query):
        present = set(map(int, pool))
        relations = set(normalized_words(query)) & RELATION_WORDS
        return {
            i: [
                dict(
                    target=j,
                    weight=2.0 if relations.intersection(rr) else 1.0,
                    relation_match=bool(relations.intersection(rr)),
                )
                for j, rr in self.adjacency.get(i, {}).items()
                if j in present
            ]
            for i in pool
        }


def personalized_title_pagerank(
    pool, edges, personalization, restart=0.15, tolerance=1e-10, max_iterations=200
):
    """Probability-conserving PPR, including dangling-node restart mass."""
    if not 0 < restart <= 1:
        raise ValueError("restart must be in (0,1]")
    pool = list(map(int, pool))
    index = {e: i for i, e in enumerate(pool)}
    prior = np.asarray(
        [max(0.0, float(personalization.get(e, 0.0))) for e in pool], dtype=np.float64
    )
    if prior.sum() <= 0:
        prior[:] = 1.0
    prior /= prior.sum()
    rank = prior.copy()
    out = []
    for e in pool:
        targets = [
            (index[z["target"]], float(z["weight"]))
            for z in edges.get(e, [])
            if z["target"] in index and float(z["weight"]) > 0
        ]
        total = sum(w for _, w in targets)
        out.append([(i, w / total) for i, w in targets])
    for iteration in range(max_iterations):
        new = restart * prior
        dangling = 0.0
        for i, targets in enumerate(out):
            if not targets:
                dangling += rank[i]
            for j, w in targets:
                new[j] += (1 - restart) * rank[i] * w
        new += (1 - restart) * dangling * prior
        if np.abs(new - rank).sum() < tolerance:
            rank = new
            break
        rank = new
    assert np.isfinite(rank).all() and abs(rank.sum() - 1) < 1e-8
    return dict(zip(pool, map(float, rank))), iteration + 1


def dual_chain_state(pool, scores, base_scores, edges, corpus, query, anchor_count=2, quota=1):
    """Keep independent public anchors and each anchor's own child quota."""
    pool = list(map(int, pool))
    if len(pool) != 200 or len(set(pool)) != 200:
        raise ValueError("Expected unique C200")
    if anchor_count not in [2, 3] or quota not in [1, 2]:
        raise ValueError("Unsupported quota")
    positions = {e: i for i, e in enumerate(pool)}
    base = sorted(pool, key=lambda e: (-base_scores[e], positions[e]))
    q = phrase(query)
    direct = [
        e
        for e in base
        if len("".join(normalized_words(corpus[e]["title"]))) >= 3
        and phrase(corpus[e]["title"]) in q
    ]
    anchors = []
    pages = set()
    for e in direct + base:
        page = corpus[e]["title"]
        if page not in pages:
            anchors.append(e)
            pages.add(page)
        if len(anchors) == anchor_count:
            break
    state = anchors.copy()
    trace = []
    for anchor in anchors:
        children = sorted(
            {z["target"] for z in edges.get(anchor, []) if z["target"] != anchor},
            key=lambda e: (-scores[e], positions[e]),
        )
        chosen = children[:quota]
        for e in chosen:
            if e not in state:
                state.append(e)
        trace.append(dict(anchor=anchor, children=chosen))
    state.extend(
        e for e in sorted(pool, key=lambda e: (-scores[e], positions[e])) if e not in state
    )
    state = state[:20]
    assert (
        len(state) == 20
        and len(set(state)) == 20
        and set(state) <= set(pool)
        and set(anchors) <= set(state)
    )
    return state, trace
