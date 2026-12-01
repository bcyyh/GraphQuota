"""Mechanical backend correction; source-only selection, then one target replay."""
import sys, json, time, subprocess, traceback, hashlib
from pathlib import Path

W = Path("./workspace/graphquota")
O = W / "graph_consistent"
P = Path("./workspace/bridge_cache")
R = Path("./workspace")
PY = "python"
sys.path.insert(0, str(R / "baseline_workspace/src"))
from graphquota.evidence_chain_ordering import TitleGraphIndex


def read(p):
    return json.loads(p.read_text())


def status(s, **kw):
    (O / "pipeline_status.json").write_text(json.dumps(dict(status=s, **kw), indent=2))


try:
    status("SOURCE_BACKEND_EQUIVALENCE_CHECK")
    checks = []
    for ds in ["hotpotqa", "musique"]:
        corpus = read(P / "external_train" / ds / "public_corpus.json")
        aho = TitleGraphIndex(corpus)
        module = sys.modules.pop("ahocorasick", None)
        sys.modules["ahocorasick"] = None
        try:
            regex = TitleGraphIndex(corpus)
        finally:
            sys.modules.pop("ahocorasick", None)
            if module is not None:
                sys.modules["ahocorasick"] = module
        assert aho.adjacency == regex.adjacency
        assert all(
            list(aho.adjacency[e].items()) == list(regex.adjacency[e].items())
            for e in aho.adjacency
        )
        checks.append(dict(dataset=ds, corpus_nodes=len(corpus), exact_edges_and_order_equal=True))
    (O / "backend_equivalence.json").write_text(
        json.dumps(dict(status="PASS", checks=checks, gold_opened=False), indent=2)
    )
    while not (O / "external_graph_frozen_policy.json").exists():
        status("WAITING_FOR_SOURCE_ONLY_CALIBRATION")
        time.sleep(10)
    old = read(W / "external_graph_frozen_policy.json")
    new = read(O / "external_graph_frozen_policy.json")
    (O / "freeze_receipt_before_target_replay.json").write_text(
        json.dumps(
            dict(
                status="FROZEN_SOURCE_ONLY_AFTER_BACKEND_CORRECTION",
                graph_policy_same_as_original=old["graph_selected"] == new["graph_selected"],
                ordering_policy_same_as_original=old["ordering_selected"]
                == new["ordering_selected"],
                old_graph=old["graph_selected"],
                new_graph=new["graph_selected"],
                old_order=old["ordering_selected"],
                new_order=new["ordering_selected"],
                module_sha256=hashlib.sha256(
                    (
                        R / "baseline_workspace/src/graphquota/evidence_chain_ordering.py"
                    ).read_bytes()
                ).hexdigest(),
                target_gold_used_for_selection=False,
                correction="Fallback now includes all nested exact title prefixes; both backends insert matches in sorted order.",
            ),
            indent=2,
        )
    )
    for stage in ["infer", "score"]:
        status("TARGET_" + stage.upper())
        with (W / "logs" / ("consistent_graph_" + stage + ".log")).open("a") as f:
            subprocess.run(
                [
                    PY,
                    str(W / "code/external_title_graph.py"),
                    "--stage",
                    stage,
                    "--previous",
                    str(P),
                    "--legacy",
                    "./workspace/dense_cache",
                    "--source",
                    str(R / "baseline_workspace/src"),
                    "--output",
                    str(O),
                ],
                check=True,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
    status("PUBLIC_GRAPH_VALIDATION")
    with (W / "logs/consistent_graph_validate.log").open("a") as f:
        subprocess.run(
            [PY, str(W / "code/validate_graph_public.py"), "--work", str(O)],
            check=True,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    status("COMPLETE_CONSISTENT_GRAPH_REPLICA")
    (O / "status.json").write_text(
        json.dumps(
            dict(
                status="COMPLETE_CONSISTENT_GRAPH_REPLICA",
                source_query_count=200,
                target_query_count=3000,
                gold_used_for_parameter_fit="source train/validation only",
            )
        )
    )
except Exception:
    status("FAILED", error=traceback.format_exc())
    raise
