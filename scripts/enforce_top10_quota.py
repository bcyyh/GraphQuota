"""Complete the requested hard Top10 quota without changing sets or Top2."""
import json, sys, shutil, subprocess, hashlib
from pathlib import Path

W = Path("./workspace/graphquota")
P = W / "graph_consistent"
O = W / "graph_quota_top10"
R = Path("./workspace")
sys.path.insert(0, str(R / "baseline_workspace/src"))
from graphquota.evidence_chain_ordering import preserve_quota_prefix


def read(p):
    return json.loads(p.read_text())


assert read(P / "status.json")["status"] == "COMPLETE_CONSISTENT_GRAPH_REPLICA"
O.mkdir(exist_ok=True)
shutil.copytree(P / "graphs", O / "graphs", dirs_exist_ok=True)
policy = read(P / "external_graph_frozen_policy.json")
policy["quota_top10_serialization"] = dict(
    limit=10, keep_prefix=2, selection="fixed structural constraint; no target-gold tuning"
)
(O / "external_graph_frozen_policy.json").write_text(json.dumps(policy, indent=2))
receipts = []
for ds in ["2wikimultihopqa", "hotpotqa", "musique"]:
    dest = O / "external_public" / ds
    dest.mkdir(parents=True, exist_ok=True)
    changed = 0
    before = 0
    for path in sorted((P / "external_public" / ds).glob("[0-9]*.json")):
        row = read(path)
        protected = {e for z in row["quota_trace"] for e in [z["anchor"], *z["children"]]}
        audits = {}
        for method in ["TitleGraph_Selected", "TitleGraph_quota", "TitleGraph_corelocked_quota"]:
            old = row["arms"][method]
            new, audit = preserve_quota_prefix(old, protected)
            assert old[:2] == new[:2] and set(old) == set(new)
            row["arms"][method] = new
            audits[method] = audit
        before += int(not protected <= set(read(path)["arms"]["TitleGraph_Selected"][:10]))
        changed += int(audits["TitleGraph_Selected"]["changed"])
        row["quota_top10_audit"] = audits
        row["parent_public_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (dest / path.name).write_text(json.dumps(row, ensure_ascii=False))
        assert protected <= set(row["arms"]["TitleGraph_Selected"][:10])
    assert len(list(dest.glob("[0-9]*.json"))) == 1000
    receipts.append(
        dict(
            dataset=ds,
            queries=1000,
            before_quota_outside_top10=before,
            after_quota_outside_top10=0,
            changed_orders=changed,
            all_S20_sets_and_Top2_unchanged=True,
        )
    )
    (dest / "status.json").write_text(
        json.dumps(dict(status="COMPLETE_PUBLIC_GRAPH_TOP10", N=1000, gold_opened=False))
    )
(O / "public_top10_receipt.json").write_text(
    json.dumps(
        dict(
            status="COMPLETE_PUBLIC_TOP10_CONSTRAINT",
            cohorts=receipts,
            parameter_selection=False,
            target_gold_opened=False,
        ),
        indent=2,
    )
)
print("PUBLIC_TOP10_INVARIANTS_PASS", receipts, flush=True)
for stage in ["score"]:
    subprocess.run(
        [
            "python",
            str(W / "code/external_title_graph.py"),
            "--stage",
            stage,
            "--previous",
            "./workspace/bridge_cache",
            "--source",
            str(R / "baseline_workspace/src"),
            "--output",
            str(O),
        ],
        check=True,
    )
subprocess.run(["python", str(W / "code/validate_graph_public.py"), "--work", str(O)], check=True)
(O / "status.json").write_text(
    json.dumps(
        dict(
            status="COMPLETE_PUBLIC_QUOTA_TOP10_AND_OFFLINE_SCORE",
            query_count=3000,
            target_gold_used_for_parameter_fit=False,
            graph_and_gap_parameters_unchanged=True,
        )
    )
)
print("TOP10_QUOTA_REPLAY_COMPLETE", flush=True)
