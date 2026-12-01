"""One-shot offline scoring of precommitted new-query predictions."""
import os, time, json, hashlib

os.environ["OPENBLAS_NUM_THREADS"] = "4"
from pathlib import Path
import numpy as np

W = Path("./workspace/hotpot")
D = W / "hotpot_new"
read = lambda p: json.loads(p.read_text())
while not (D / "inference_status.json").exists():
    time.sleep(15)
status = read(D / "inference_status.json")
assert status["labels_read"] is False and status["weight_updates"] == 0
gold = read(D / "supervision.json")
queries = read(D / "public_queries.json")
corp = read(D / "public_corpus.json")
assert [r["id"] for r in gold] == [r["id"] for r in queries]
per = []
methods = None
for i, g in enumerate(gold):
    r = read(D / "public_results" / f"{i:05d}.json")
    assert r["id"] == g["id"] and r["gold_read"] is False
    supports = set(g["supports"])
    arms = {}
    for name, ids in r["arms"].items():
        assert len(ids) == len(set(ids)) == 20
        pool = r["natural_pool"] if name in ["Dense_BGE_M3", "Pointwise512_NoPG"] else r["pg_pool"]
        assert len(pool) == len(set(pool)) == 200 and set(ids) <= set(pool)
        m = {}
        for k in [2, 5, 10, 20]:
            hit = len(supports & {corp[e]["title"] for e in ids[:k]})
            m["recall" + str(k)] = hit / len(supports)
            m["complete" + str(k)] = int(hit == len(supports))
        m["pool_complete200"] = int(supports <= {corp[e]["title"] for e in pool})
        arms[name] = m
    per.append(
        dict(
            id=g["id"],
            support_titles=g["supports"],
            public_context_disjoint=g["public_context_disjoint"],
            source_support_disjoint=not g["source_support_overlap"],
            old_eval_support_disjoint=not g["old_eval_support_overlap"],
            arms=arms,
        )
    )
    methods = sorted(arms)
parent = list(range(500))
owner = {}


def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


for i, g in enumerate(gold):
    for t in g["supports"]:
        if t in owner:
            parent[find(i)] = find(owner[t])
        else:
            owner[t] = i
_, ix = np.unique([find(i) for i in range(500)], return_inverse=True)
nc = int(ix.max() + 1)
rng = np.random.default_rng(20261027)
counts = np.asarray(
    [np.bincount(rng.integers(nc, size=nc), minlength=nc) for _ in range(10000)], float
)
den = counts @ np.bincount(ix, minlength=nc)
boots = {}
summary = []
metrics = list(per[0]["arms"][methods[0]])
for method in methods:
    boots[method] = {}
    for k in metrics:
        values = np.array([r["arms"][method][k] for r in per])
        boots[method][k] = (counts @ np.bincount(ix, weights=values, minlength=nc)) / den
    summary.append(
        dict(
            method=method,
            N=500,
            **{k: float(np.mean([r["arms"][method][k] for r in per])) for k in metrics},
        )
    )
target = "PG_GraphQuotaTop10"
contrasts = []
for baseline in ["Pointwise512_NoPG", "PG_Pointwise512", "PG_GraphPointwise"]:
    for metric in ["complete20", "recall2", "recall5", "complete5"]:
        delta = (boots[target][metric] - boots[baseline][metric]) * 100
        p = min(1.0, 2 * min(((delta <= 0).sum() + 1) / 10001, ((delta >= 0).sum() + 1) / 10001))
        point = 100 * (
            next(r for r in summary if r["method"] == target)[metric]
            - next(r for r in summary if r["method"] == baseline)[metric]
        )
        contrasts.append(
            dict(
                target=target,
                baseline=baseline,
                metric=metric,
                difference_pp=point,
                ci95_pp=np.quantile(delta, [0.025, 0.975]).tolist(),
                bootstrap_p=float(p),
                primary=metric == "complete20",
                components=nc,
                replicates=10000,
                seed=20261027,
            )
        )
family = sorted([r for r in contrasts if r["primary"]], key=lambda r: r["bootstrap_p"])
prev = 0.0
for i, r in enumerate(family):
    prev = max(prev, min(1.0, r["bootstrap_p"] * (len(family) - i)))
    r["holm_primary_p"] = prev
subsets = {}
for name in ["public_context_disjoint", "source_support_disjoint", "old_eval_support_disjoint"]:
    rr = [r for r in per if r[name]]
    subsets[name] = dict(
        N=len(rr),
        metrics=[
            dict(
                method=m,
                **{
                    k: float(np.mean([r["arms"][m][k] for r in rr])) if rr else None
                    for k in metrics
                },
            )
            for m in methods
        ],
        formal_significance_claim=False,
    )
out = D / "evaluation"
out.mkdir(exist_ok=True)
for name, value in [
    ("per_query.json", per),
    ("summary.json", summary),
    ("paired_bootstrap.json", dict(contrasts=contrasts, primary_family_size=3)),
    ("subsets.json", subsets),
    ("components.json", dict(assignments=ix.tolist(), components=nc)),
]:
    (out / name).write_text(json.dumps(value, indent=2))
(out / "status.json").write_text(
    json.dumps(
        dict(
            status="COMPLETE_ONE_SHOT_FROZEN_TRANSFER",
            N=500,
            components=nc,
            replicates=10000,
            new_weight_updates=0,
            target_fitting=False,
            question_disjoint=True,
            document_independence="measured subset sizes, not assumed",
            pretraining_exposure="unknown",
            full_wikipedia_benchmark=False,
            source_policy_sha256=status["frozen_policy_sha256"],
            predictions_committed_before_gold_scoring=True,
        ),
        indent=2,
    )
)
print("NEW_QUERY_ONE_SHOT_METRICS", json.dumps(summary), flush=True)
print("NEW_QUERY_PRIMARY_CONTRASTS", json.dumps(family), flush=True)
