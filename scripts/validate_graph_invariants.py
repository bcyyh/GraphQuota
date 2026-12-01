"""Public-only budget, pool, quota and closed-form PPR audits."""
import json, sys, hashlib, argparse
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--work", type=Path, default=Path("./workspace/graphquota"))
a = p.parse_args()
W = a.work
PREV = Path("./workspace/bridge_cache")
R = Path("./workspace")
sys.path.insert(0, str(R / "baseline_workspace/src"))
from graphquota.evidence_chain_ordering import (
    TitleGraphIndex,
    personalized_title_pagerank,
    normalized_words,
)


def read(p):
    return json.loads(p.read_text())


report = []
frozen = read(W / "external_graph_frozen_policy.json")["graph_selected"]
for ds in ["2wikimultihopqa", "hotpotqa", "musique"]:
    corp = read(PREV / "portable" / ds / "public_corpus.json")
    queries = read(PREV / "portable" / ds / "public_queries.json")
    adj = read(W / "graphs" / (ds + "_adjacency.json"))["adjacency"]
    index = object.__new__(TitleGraphIndex)
    index.adjacency = {int(e): {int(j): v for j, v in zz.items()} for e, zz in adj.items()}
    audited = 0
    closed = []
    for qi, q in enumerate(queries):
        row = read(W / "external_public" / ds / f"{qi:05d}.json")
        old = read(PREV / "external_repaired" / ds / "rows" / f"{qi:05d}.json")
        assert row["pool"] == old["arms"]["PGBridge_ZeroShot2"]["pool"] and row["id"] == q["id"]
        assert (
            row["graph_policy"] == frozen
            and row["label_files_opened"] is False
            and row["new_encoder_calls"] == 0
        )
        assert len(set(row["pool"])) == 200
        for state in row["arms"].values():
            assert len(state) == len(set(state)) == 20 and set(state) <= set(row["pool"])
        for name in ["ZeroShot", "Adapted"]:
            target = old["arms"][
                "PGBridge_ZeroShot2" if name == "ZeroShot" else "PGBridge_Adapted"
            ]["final"]
            assert (
                set(row["arms"][name + "Set_SingleOrder"])
                == set(target)
                == set(row["arms"][name + "Set_DeficitOrder"])
            )
        selected = row["arms"]["TitleGraph_Selected"]
        assert all(
            t["anchor"] in selected and set(t["children"]) <= set(selected)
            for t in row["quota_trace"]
        )
        audited += 1
        if row.get("quota_top10_audit"):
            assert all(
                t["anchor"] in selected[:10] and set(t["children"]) <= set(selected[:10])
                for t in row["quota_trace"]
            )
        if qi in [0, 499, 999]:
            pool = row["pool"]
            pos = {e: i for i, e in enumerate(pool)}
            edges = index.pool_edges(pool, q["query"])
            prior = {e: float(i < 8) for i, e in enumerate(pool)}
            rank, iterations = personalized_title_pagerank(
                pool, edges, prior, restart=frozen["restart"]
            )
            pv = np.array([prior[e] for e in pool])
            pv /= pv.sum()
            transition = np.zeros((200, 200))
            for i, e in enumerate(pool):
                total = sum(z["weight"] for z in edges[e])
                if total:
                    for z in edges[e]:
                        transition[i, pos[z["target"]]] += z["weight"] / total
                else:
                    transition[i] = pv
            exact = np.linalg.solve(
                np.eye(200) - (1 - frozen["restart"]) * transition.T, frozen["restart"] * pv
            )
            error = float(np.max(np.abs(exact - np.array([rank[e] for e in pool]))))
            assert error < 1e-8
            closed.append(
                dict(query_id=q["id"], max_closed_form_error=error, iterations=iterations)
            )
    report.append(
        dict(
            dataset=ds,
            queries=audited,
            fixed_C200_and_S20=True,
            same_set_order_controls_preserved=True,
            quota_nodes_preserved=True,
            closed_form_ppr_checks=closed,
        )
    )
(W / "independent_graph_public_validation.json").write_text(
    json.dumps(
        dict(
            status="PASS",
            evaluation_gold_opened=False,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            cohorts=report,
        ),
        indent=2,
    )
)
print("PUBLIC_GRAPH_AUDIT_PASS", report, flush=True)
