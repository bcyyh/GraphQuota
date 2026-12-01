"""Source-train calibration, public title-graph inference, separate offline scoring."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import argparse, collections, hashlib, itertools, json, sys, time
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--stage", choices=["calibrate", "infer", "score"], required=True)
p.add_argument("--previous", type=Path, required=True)
p.add_argument("--legacy", type=Path)
p.add_argument("--source", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
sys.path.insert(0, str(a.source))
from graphquota.evidence_chain_ordering import (
    TitleGraphIndex,
    personalized_title_pagerank,
    dual_chain_state,
    deficit_gated_order,
)
from graphquota.passage_chain_assembly import fused_passage_scores, chain_interleaved_order

a.output.mkdir(parents=True, exist_ok=True)


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def write(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, allow_nan=False), encoding="utf8")


def links_for(edges):
    out = {}
    for anchor, zz in edges.items():
        for z in zz:
            out.setdefault(z["target"], []).append(dict(anchor=anchor, strength=z["weight"]))
    return out


def context(query, corp, pool, single, dense, joint, index):
    base = fused_passage_scores(pool, single, dense, {}, 0.5, 0.0)
    edges = index.pool_edges(pool, query)
    top = sorted(pool, key=lambda e: (-base[e], pool.index(e)))[:8]
    prior = {e: float(np.exp(4 * base[e])) if e in top else 0.0 for e in pool}
    ranks = {}
    for restart in [0.15, 0.3]:
        ranks[restart] = personalized_title_pagerank(pool, edges, prior, restart=restart)[0]
    js = {e: 0.0 for e in pool}
    for z in joint:
        e = z["incoming"]
        if e in js and z["anchor"] in pool:
            js[e] = max(js[e], float(1 / (1 + np.exp(-np.clip(z["score"], -30, 30)))))
    return dict(
        query=query,
        corp=corp,
        pool=pool,
        single=single,
        base=base,
        edges=edges,
        links=links_for(edges),
        ranks=ranks,
        joint=js,
    )


def graph_state(c, cfg, previous, core):
    pool = c["pool"]
    rank = c["ranks"][cfg["restart"]]
    maximum = max(rank.values()) or 1.0
    scores = {
        e: (1 - cfg["mix"]) * c["base"][e]
        + cfg["mix"] * np.sqrt(rank[e] / maximum)
        + cfg["joint_weight"] * c["joint"][e]
        for e in pool
    }
    if cfg["mode"] == "pointwise":
        state = sorted(pool, key=lambda e: (-scores[e], pool.index(e)))[:20]
        trace = []
    else:
        state, trace = dual_chain_state(
            pool, scores, c["base"], c["edges"], c["corp"], c["query"], cfg["anchors"], cfg["quota"]
        )
        if cfg["mode"] == "corelocked_quota":
            locked = sorted(set(core) & set(previous), key=lambda e: (-c["base"][e], pool.index(e)))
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


def ordered(c, state, scores, cfg):
    if cfg["mode"] == "single":
        return sorted(state, key=lambda e: (-c["single"][e], c["pool"].index(e)))
    high = cfg["high"]
    drop = cfg["drop"]
    return deficit_gated_order(
        state,
        c["single"],
        scores,
        c["links"],
        float("inf") if drop is None else drop,
        float("inf") if high is None else high,
    )[0]


def metric(ids, corp, supports, dataset):
    keys = [r["title"] if dataset != "musique" else r["text"] for r in corp]
    result = {}
    for k in [2, 5, 10, 20]:
        hit = len(supports & {keys[e] for e in ids[:k]})
        result["recall" + str(k)] = round(hit / len(supports), 4)
        result["complete" + str(k)] = int(hit == len(supports))
    return result


if a.stage == "calibrate":
    data = []
    gaps = []
    seconds = time.time()
    for name in ["hotpotqa", "musique"]:
        d = a.previous / "external_train" / name
        corp = read(d / "public_corpus.json")
        queries = read(d / "public_queries.json")
        gold = {r["id"]: r for r in read(d / "supervision/gold.json")}
        index = TitleGraphIndex(corp)
        print("SOURCE_PUBLIC_GRAPH_READY", name, len(corp), index.backend, flush=True)
        write(
            a.output / "graphs" / f"{name}_train_adjacency.json",
            dict(adjacency=index.adjacency, backend=index.backend),
        )
        for qi, q in enumerate(queries):
            old = read(a.previous / "external_train_states" / name / "rows" / f"{qi:05d}.json")
            arm = old["arms"]["AdaptedTrajectory"]
            prefix = arm["prefixes"][min(1, len(arm["prefixes"]) - 1)]
            state = prefix["final"]
            core = prefix["core"]
            with np.load(d / "features" / f"{qi:05d}.npz") as z:
                pool = z["pool"].tolist()
                single = dict(zip(pool, map(float, z["single"])))
                dense = dict(zip(pool, map(float, z["dense"])))
            c = context(q["query"], corp, pool, single, dense, old["joint_cache"], index)
            g = gold[q["id"]]
            c.update(
                id=q["id"],
                dataset=name,
                partition=g["partition"],
                supports=set(g["supports"]),
                previous=state,
                core=core,
            )
            data.append(c)
            if g["partition"] == "train":
                ss = sorted(state, key=lambda e: -single[e])
                gaps.append((single[ss[0]] - single[ss[1]], single[ss[1]]))
    graph_grid = [
        dict(mode=mode, mix=m, restart=r, anchors=n, quota=k, joint_weight=j)
        for mode, m, r, n, k, j in itertools.product(
            ["quota", "corelocked_quota"],
            [0.25, 0.5, 0.75],
            [0.15, 0.3],
            [2, 3],
            [1, 2],
            [0.0, 0.25],
        )
    ]
    # A graph-only pointwise control shares the same calibrated weights; it is not
    # relabeled as the full native HippoRAG system.
    graph_summary = []
    for ci, cfg in enumerate(graph_grid):
        totals = {part: collections.Counter() for part in ["train", "validation"]}
        for c in data:
            state, sc, trace = graph_state(c, cfg, c["previous"], c["core"])
            rr = metric(state, c["corp"], c["supports"], c["dataset"])
            ss = totals[c["partition"]]
            ss["N"] += 1
            for k, v in rr.items():
                ss[k] += v
        graph_summary.append(
            dict(
                config=ci,
                policy=cfg,
                **{
                    part: {k: v / s["N"] if k != "N" else v for k, v in s.items()}
                    for part, s in totals.items()
                },
            )
        )
    best = max(
        graph_summary,
        key=lambda z: (
            z["validation"]["complete20"],
            z["validation"]["complete5"],
            z["validation"]["recall5"],
            z["validation"]["recall2"],
            -z["policy"]["anchors"] * z["policy"]["quota"],
            -z["config"],
        ),
    )
    gapvalues = np.asarray(gaps)
    drops = sorted(set(float(np.quantile(gapvalues[:, 0], q)) for q in [0.25, 0.5, 0.75]))
    highs = sorted(set(float(np.quantile(gapvalues[:, 1], q)) for q in [0.25, 0.5, 0.75]))
    order_grid = [dict(mode="single")] + [
        dict(mode="deficit", drop=d, high=h)
        for d, h in itertools.product(drops + [None], highs + [None])
    ]
    order_summary = []
    for oi, cfg in enumerate(order_grid):
        totals = {part: collections.Counter() for part in ["train", "validation"]}
        for c in data:
            # Same source set in every ordering candidate.
            order = ordered(c, c["previous"], c["base"], cfg)
            rr = metric(order, c["corp"], c["supports"], c["dataset"])
            s = totals[c["partition"]]
            s["N"] += 1
            for k, v in rr.items():
                s[k] += v
        order_summary.append(
            dict(
                config=oi,
                policy=cfg,
                **{
                    part: {k: v / s["N"] if k != "N" else v for k, v in s.items()}
                    for part, s in totals.items()
                },
            )
        )
    obest = max(
        order_summary,
        key=lambda z: (
            z["validation"]["recall2"],
            z["validation"]["recall5"],
            z["validation"]["complete5"],
            -z["config"],
        ),
    )
    result = dict(
        status="FROZEN_SOURCE_TRAIN200_ONLY",
        graph_selected=best["policy"],
        ordering_selected=obest["policy"],
        graph_grid=graph_summary,
        ordering_grid=order_summary,
        source_train_N=sum(c["partition"] == "train" for c in data),
        source_validation_N=sum(c["partition"] == "validation" for c in data),
        evaluation_gold_opened=False,
        joint_features="Only previously computed public Bridge512 pairs; missing pair contribution zero. No extra CE jobs hidden.",
        graph_selection="Validation C20,C5,R5,R2; fewer quota slots; fixed grid order",
        ordering_selection="Validation R2,R5,C5; fixed grid order, on exactly the same source sets",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seconds=time.time() - seconds,
    )
    write(a.output / "external_graph_frozen_policy.json", result)
    print("SOURCE_FROZEN_GRAPH_AND_ORDER", json.dumps(dict(graph=best, order=obest)), flush=True)

elif a.stage == "infer":
    policy = read(a.output / "external_graph_frozen_policy.json")
    cfg = policy["graph_selected"]
    ocfg = policy["ordering_selected"]
    for name in ["2wikimultihopqa", "hotpotqa", "musique"]:
        d = a.previous / "portable" / name
        corp = read(d / "public_corpus.json")
        queries = read(d / "public_queries.json")
        index = TitleGraphIndex(corp)
        dest = a.output / "external_public" / name
        dest.mkdir(parents=True, exist_ok=True)
        begin = time.time()
        print("TARGET_PUBLIC_GRAPH_READY", name, len(corp), index.backend, flush=True)
        write(
            a.output / "graphs" / f"{name}_adjacency.json",
            dict(adjacency=index.adjacency, backend=index.backend),
        )
        # Dense C200 scores are already available in the previous open-corpus run.
        olddense = (
            (a.legacy / "external" / name / "bge_m3")
            if a.legacy
            else a.previous.parent.parent
            / "official_twoway_20261024_v1/server_run/external"
            / name
            / "bge_m3"
        )
        sv = np.load(olddense / "corpus_vectors.npy", mmap_mode="r")
        qv = np.load(olddense / "query_vectors.npy", mmap_mode="r")
        for qi, q in enumerate(queries):
            path = dest / f"{qi:05d}.json"
            if path.exists():
                continue
            old = read(a.previous / "external_repaired" / name / "rows" / path.name)
            zero = old["arms"]["PGBridge_ZeroShot2"]
            adapted = old["arms"]["PGBridge_Adapted"]
            pool = zero["pool"]
            with np.load(
                a.previous / "external_repaired" / name / "actions" / f"{qi:05d}.npz"
            ) as z:
                assert z["pool"].tolist() == pool
                single = dict(zip(pool, map(float, z["single512"])))
            dense = {e: float(sv[e] @ qv[qi]) for e in pool}
            c = context(q["query"], corp, pool, single, dense, old["joint_cache"], index)
            arms = {}
            for title, z in [("ZeroShot", zero), ("Adapted", adapted)]:
                state = z["final"]
                arms[title + "Set_SingleOrder"] = sorted(
                    state, key=lambda e: (-single[e], pool.index(e))
                )
                arms[title + "Set_DeficitOrder"] = ordered(c, state, c["base"], ocfg)
                assert (
                    set(arms[title + "Set_SingleOrder"])
                    == set(arms[title + "Set_DeficitOrder"])
                    == set(state)
                )
            state, scores, trace = graph_state(c, cfg, zero["final"], zero["core"])
            arms["TitleGraph_Selected"] = ordered(c, state, scores, ocfg)
            for mode in ["pointwise", "quota", "corelocked_quota"]:
                z = dict(cfg, mode=mode)
                ss, sc, tt = graph_state(c, z, zero["final"], zero["core"])
                arms["TitleGraph_" + mode] = ordered(c, ss, sc, ocfg)
            write(
                path,
                dict(
                    id=q["id"],
                    index=qi,
                    dataset=name,
                    pool=pool,
                    arms=arms,
                    graph_policy=cfg,
                    ordering_policy=ocfg,
                    quota_trace=trace,
                    core=zero["core"],
                    label_files_opened=False,
                    candidate_count=200,
                    final_count=20,
                    new_encoder_calls=0,
                    public_joint_cache_entries=len(old["joint_cache"]),
                ),
            )
            if qi % 200 == 0:
                print("TITLE_GRAPH_PUBLIC", name, qi + 1, round(time.time() - begin, 1), flush=True)
        assert len(list(dest.glob("[0-9]*.json"))) == 1000
        write(
            dest / "status.json",
            dict(status="COMPLETE_PUBLIC_GRAPH_INFERENCE", N=1000, evaluation_gold_opened=False),
        )

else:
    allrows = []
    summaries = []
    for name in ["2wikimultihopqa", "hotpotqa", "musique"]:
        d = a.previous / "portable" / name
        corp = read(d / "public_corpus.json")
        gold = {r["id"]: set(r["supports"]) for r in read(d / "supervision/gold.json")["queries"]}
        rows = []
        for path in sorted((a.output / "external_public" / name).glob("[0-9]*.json")):
            r = read(path)
            supports = gold[r["id"]]
            for method, ids in r["arms"].items():
                assert len(ids) == 20 and len(set(ids)) == 20 and set(ids) <= set(r["pool"])
                z = dict(
                    dataset=name,
                    id=r["id"],
                    index=r["index"],
                    method=method,
                    **metric(ids, corp, supports, name),
                )
                keys = {
                    corp[e]["title"] if name != "musique" else corp[e]["text"] for e in r["pool"]
                }
                z["pool_complete200"] = int(supports <= keys)
                rows.append(z)
        assert len(rows) == 8000
        for method in sorted({r["method"] for r in rows}):
            rr = [r for r in rows if r["method"] == method]
            summaries.append(
                dict(
                    dataset=name,
                    method=method,
                    N=len(rr),
                    **{
                        k: float(np.mean([r[k] for r in rr]))
                        for k in [
                            "recall2",
                            "recall5",
                            "recall10",
                            "recall20",
                            "complete2",
                            "complete5",
                            "complete10",
                            "complete20",
                            "pool_complete200",
                        ]
                    },
                )
            )
        allrows.extend(rows)
    write(a.output / "external_graph_per_query.json", allrows)
    write(a.output / "external_graph_summary.json", summaries)
    for r in summaries:
        print(json.dumps(r), flush=True)
