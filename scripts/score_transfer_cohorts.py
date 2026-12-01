"""Separate offline gold scoring, component CIs, and exact paired sensitivity."""
import os, json, time, math

os.environ.update(OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4")
from pathlib import Path
import numpy as np

W = Path("./workspace/transfer")
read = lambda p: json.loads(p.read_text())
write = lambda p, x: p.write_text(json.dumps(x, indent=2))
names = ["2wikimultihopqa", "musique", "hotpotqa"]
target = "PG_GraphQuotaTop10"
metrics = ["recall2", "recall5", "recall20", "complete5", "complete20", "pool_complete200"]
while not all((W / "new_transfer" / d / "inference_status.json").exists() for d in names):
    time.sleep(15)
summary = []
contrasts = []
components = []
allper = {}
subsets = []
allabs = []


def exact_p(delta, ix, scale):
    cc = np.rint(np.bincount(ix, weights=delta * scale)).astype(int)
    cc = cc[cc != 0]
    dist = {0: 1}
    for c in cc:
        nxt = {}
        for s, n in dist.items():
            nxt[s + int(c)] = nxt.get(s + int(c), 0) + n
            nxt[s - int(c)] = nxt.get(s - int(c), 0) + n
        dist = nxt
    observed = int(round(float(delta.sum() * scale)))
    return sum(n for s, n in dist.items() if abs(s) >= abs(observed)) / (2 ** len(cc)), len(cc)


for ds in names:
    D = W / "new_transfer" / ds
    g = read(D / "supervision.json")
    gold = g["queries"]
    corp = read(D / "public_corpus.json")
    N = len(gold)
    per = []
    methods = None
    for i, r in enumerate(gold):
        pred = read(D / "public_results" / f"{i:05d}.json")
        assert pred["id"] == r["id"] and pred["gold_read"] is False
        sup = set(r["supports"])
        unit = (
            lambda e: corp[e]["text"]
            if g["unit"] == "exact_title_newline_paragraph"
            else corp[e]["title"]
        )
        arms = {}
        for method, ids in pred["arms"].items():
            pool = (
                pred["natural_pool"]
                if method
                in ["Dense_BGE_M3", "Pointwise512_NoPG", "MMR", "HopRAG_StaticArrival_Style"]
                else pred["pg_pool"]
            )
            assert (
                len(ids) == len(set(ids)) == 20
                and len(pool) == len(set(pool)) == 200
                and set(ids) <= set(pool)
            )
            z = {}
            for k in [2, 5, 20]:
                hit = len(sup & {unit(e) for e in ids[:k]})
                z["recall" + str(k)] = hit / len(sup)
                z["complete" + str(k)] = int(hit == len(sup))
            z["pool_complete200"] = int(sup <= {unit(e) for e in pool})
            arms[method] = z
        methods = sorted(arms)
        per.append(
            dict(
                id=r["id"],
                supports=r["supports"],
                support_titles=r["support_titles"],
                public_context_disjoint=r["public_context_disjoint"],
                arms=arms,
            )
        )
    parent = list(range(N))
    owner = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, r in enumerate(gold):
        for t in r["support_titles"]:
            if t in owner:
                parent[find(i)] = find(owner[t])
            else:
                owner[t] = i
    _, ix = np.unique([find(i) for i in range(N)], return_inverse=True)
    nc = int(ix.max() + 1)
    sizes = np.bincount(ix)
    components.append(
        dict(
            dataset=ds,
            N=N,
            components=nc,
            largest_component=int(sizes.max()),
            assignments=ix.tolist(),
        )
    )
    rng = np.random.default_rng(20261027)
    counts = np.asarray(
        [np.bincount(rng.integers(nc, size=nc), minlength=nc) for _ in range(10000)], float
    )
    den = counts @ sizes
    boot = {}
    means = {}
    scale = math.lcm(*(len(r["supports"]) for r in gold))
    for m in methods:
        boot[m] = {}
        means[m] = {}
        for k in metrics:
            value = np.array([r["arms"][m][k] for r in per])
            means[m][k] = float(value.mean())
            boot[m][k] = (counts @ np.bincount(ix, weights=value, minlength=nc)) / den
            allabs.append(
                dict(
                    dataset=ds,
                    method=m,
                    metric=k,
                    mean=means[m][k],
                    ci95=np.quantile(boot[m][k], [0.025, 0.975]).tolist() if nc > 1 else None,
                )
            )
        summary.append(dict(dataset=ds, method=m, N=N, components=nc, **means[m]))
        dis = [r for r in per if r["public_context_disjoint"]]
        subsets.append(
            dict(
                dataset=ds,
                method=m,
                N=len(dis),
                **{
                    k: float(np.mean([r["arms"][m][k] for r in dis])) if dis else None
                    for k in metrics
                },
                formal_significance_claim=False,
            )
        )
    for base in [m for m in methods if m != target]:
        for k in metrics:
            draw = 100 * (boot[target][k] - boot[base][k])
            delta = np.array([r["arms"][target][k] - r["arms"][base][k] for r in per])
            p, discord = exact_p(delta, ix, scale if k.startswith("recall") else 1)
            bp = min(1.0, 2 * min(((draw <= 0).sum() + 1) / 10001, ((draw >= 0).sum() + 1) / 10001))
            contrasts.append(
                dict(
                    dataset=ds,
                    target=target,
                    baseline=base,
                    metric=k,
                    difference_pp=100 * (means[target][k] - means[base][k]),
                    ci95_pp=np.quantile(draw, [0.025, 0.975]).tolist() if nc > 1 else None,
                    bootstrap_p=float(bp),
                    exact_component_signflip_p=p,
                    discordant_components=discord,
                    primary=ds != "hotpotqa" and k == "complete20",
                    previous_Hotpot_family_unchanged=True,
                    replicates=10000,
                    components=nc,
                )
            )
    allper[ds] = per
    print("NEW_COHORT_OFFLINE_SCORING_COMPLETE", ds, N, nc, flush=True)
family = sorted(
    [r for r in contrasts if r["primary"]], key=lambda x: x["exact_component_signflip_p"]
)
assert len(family) == 12
for key, outkey in [
    ("exact_component_signflip_p", "exact_holm_primary_p"),
    ("bootstrap_p", "bootstrap_holm_primary_p"),
]:
    previous = 0.0
    for i, r in enumerate(sorted(family, key=lambda x: x[key])):
        previous = max(previous, min(1.0, r[key] * (len(family) - i)))
        r[outkey] = previous
out = W / "transfer_evaluation"
out.mkdir(exist_ok=True)
for name, value in [
    ("summary.json", summary),
    ("paired_comparisons.json", contrasts),
    ("absolute_CIs.json", allabs),
    ("components.json", components),
    ("per_query.json", allper),
    ("document_disjoint_subsets.json", subsets),
]:
    write(out / name, value)
write(
    out / "status.json",
    dict(
        status="COMPLETE_THREE_COHORT_SEVEN_ARM_TRANSFER",
        new_primary_family_size=12,
        original_main3040_modified=False,
        old_hotpot3_family_modified=False,
        target_tuning=False,
        exact_component_tests=True,
    ),
)
print("TRANSFER_EVALUATION_COMPLETE", flush=True)
