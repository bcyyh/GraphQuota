"""Frozen seven-arm paragraph retrieval; this entry point never opens labels."""
import os, sys, json, time, hashlib, gc, ast, argparse, unicodedata

os.environ.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
from pathlib import Path
import numpy as np, torch, faiss, ahocorasick
from transformers import AutoTokenizer, AutoModelForSequenceClassification

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True, choices=["2wikimultihopqa", "musique", "hotpotqa"])
a = p.parse_args()
W = Path("./workspace/transfer")
D = W / "new_transfer" / a.dataset
R = Path("./workspace")
OLD = Path("./workspace/dense_cache")
B = Path("./workspace/bridge_cache")
P = Path("./workspace/graphquota")
PREV = Path("./workspace/hotpot")
sys.path.insert(0, str(R / "baseline_workspace/src"))
from graphquota.retrieval import BGEM3Encoder
from graphquota.pg_rba import context_dense, PGRBAConfig, normalize, normalized_title
from graphquota.jce_features import encode_pairs
from graphquota.passage_chain_assembly import joint_token_windows, fused_passage_scores
from graphquota.evidence_chain_ordering import (
    TitleGraphIndex,
    personalized_title_pagerank,
    dual_chain_state,
    deficit_gated_order,
    preserve_quota_prefix,
)

read = lambda p: json.loads(p.read_text())
write = lambda p, x: p.write_text(json.dumps(x, ensure_ascii=False, allow_nan=False))
torch.set_num_threads(4)
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
torch.manual_seed(20261001)
frozen = P / "graph_quota_top10/external_graph_frozen_policy.json"
policy = read(frozen)
assert policy["graph_selected"]["joint_weight"] == 0 and policy["graph_selected"]["mode"] == "quota"
cfg = PGRBAConfig(
    use_dynamic_quota=True, use_complementary_merge=True, allow_inpool_page_sents=True
)
for path, names in [
    (P / "code/external_title_graph.py", {"links_for", "context", "graph_state", "ordered"}),
    (PREV / "code/run_hotpot_public.py", {"Runtime", "pg_pool", "graph"}),
]:
    tree = ast.parse(path.read_text())
    nodes = [
        n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names
    ]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"))
bp = read(W / "new_baseline_policy.json")
assert bp["MMR"]["lambda_relevance"] == 0.8 and bp["HopRAG_StaticArrival_Style"]["weight"] == 0.25


def mmr(pool, single, sv):
    relevance = np.array([single[e] for e in pool])
    relevance = (relevance - relevance.min()) / max(1e-12, float(relevance.max() - relevance.min()))
    sim = sv[pool] @ sv[pool].T
    chosen = [int(relevance.argmax())]
    remaining = np.ones(len(pool), bool)
    remaining[chosen] = False
    red = sim[:, chosen[0]].copy()
    while len(chosen) < 20:
        value = 0.8 * relevance - 0.2 * red
        value[~remaining] = -np.inf
        j = int(value.argmax())
        chosen.append(j)
        remaining[j] = False
        red = np.maximum(red, sim[:, j])
    return [pool[j] for j in chosen]


def static_arrival(corp):
    norm = lambda s: "".join(unicodedata.normalize("NFKC", s).replace("_", " ").split())
    titles = list(dict.fromkeys(x["title"] for x in corp))
    tp = {s: i for i, s in enumerate(titles)}
    matcher = ahocorasick.Automaton()
    keys = {}
    for i, title in enumerate(titles):
        nt = norm(title)
        if sum(c.isalnum() for c in nt) >= 2:
            keys.setdefault(nt, []).append(i)
    for nt, ids in keys.items():
        matcher.add_word(nt, ids)
    matcher.make_automaton()
    arrivals = [set(p for end, ids in matcher.iter(norm(r["text"])) for p in ids) for r in corp]
    return tp, arrivals, len(titles)


def hop_style(natural, dense, tp, arrivals, nt, corp):
    support = np.zeros(nt)
    for anchor in natural[:20]:
        for pid in arrivals[anchor]:
            support[pid] += 1
    relevance = np.array(dense)
    relevance = (relevance - relevance.min()) / max(1e-12, float(relevance.max() - relevance.min()))
    s = np.array([support[tp[corp[e]["title"]]] for e in natural])
    s /= max(1.0, float(s.max()))
    value = 0.75 * relevance + 0.25 * s
    return [natural[i] for i in np.argsort(-value, kind="stable")[:20]]


rt = Runtime()
if a.dataset != "hotpotqa":
    oldcorp = read(OLD / "external" / a.dataset / "public_corpus.json")
    oldq = read(OLD / "external" / a.dataset / "public_queries.json")
    sv = np.load(OLD / "external" / a.dataset / "bge_m3/corpus_vectors.npy")
    qv = np.load(OLD / "external" / a.dataset / "bge_m3/query_vectors.npy")
    di = np.load(OLD / "external" / a.dataset / "bge_m3/dense_top200.npz")["ids"]
    index = TitleGraphIndex(oldcorp)
    replay = []
    for qi in [0, 499, 999]:
        pg, initial = pg_pool(rt, oldq[qi]["query"], oldcorp, sv, qv[qi], di[qi].tolist())
        expected = read(OLD / "external" / a.dataset / "ours_zeroshot/rows" / f"{qi:05d}.json")
        assert pg["pool"] == expected["arms"]["Dense_PG_CoreLock2"]["pool"]
        sc, cost = rt.score512(oldq[qi]["query"], [oldcorp[e]["text"] for e in pg["pool"]])
        with np.load(B / "external_repaired" / a.dataset / "actions" / f"{qi:05d}.npz") as z:
            err = float(np.max(np.abs(sc - z["single512"])))
            assert err < 1e-4
        ids, _, _, _ = graph(
            oldcorp,
            oldq[qi]["query"],
            pg["pool"],
            sv,
            qv[qi],
            dict(zip(pg["pool"], map(float, sc))),
            index,
        )
        old = read(P / "graph_quota_top10/external_public" / a.dataset / f"{qi:05d}.json")
        assert ids == old["arms"]["TitleGraph_Selected"]
        replay.append(dict(index=qi, pool_exact=True, order_exact=True, max_score_error=err))
        print("NEW_DATASET_NATIVE_REPLAY", a.dataset, qi, flush=True)
    write(D / "native_replay.json", replay)
    del oldcorp, oldq, sv, qv, di, index
    gc.collect()
queries = read(D / "public_queries.json")
corp = read(D / "public_corpus.json")
N = len(queries)
assert N <= 500 and all(set(q) == {"id", "source_id", "query", "order"} for q in queries)
if not (D / "corpus_vectors.npy").exists():
    del rt
    gc.collect()
    torch.cuda.empty_cache()
    encoder = BGEM3Encoder(
        "./workspace/huggingface/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181"
    )
    sv = encoder.encode_corpus([r["text"] for r in corp], batch_size=32)
    qv = encoder.encode_queries([q["query"] for q in queries], batch_size=32)
    faiss.normalize_L2(sv)
    faiss.normalize_L2(qv)
    np.save(D / "corpus_vectors.npy", sv)
    np.save(D / "query_vectors.npy", qv)
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    rt = Runtime()
sv = np.load(D / "corpus_vectors.npy")
qv = np.load(D / "query_vectors.npy")
fi = faiss.IndexFlatIP(sv.shape[1])
fi.add(sv)
ds, di = fi.search(qv, 200)
np.savez_compressed(D / "dense_top200.npz", ids=di, scores=ds)
index = TitleGraphIndex(corp)
tp, arrivals, nt = static_arrival(corp)
out = D / "public_results"
out.mkdir(exist_ok=True)
(D / "score_cache").mkdir(exist_ok=True)
begin = time.time()
for i, q in enumerate(queries):
    dest = out / f"{i:05d}.json"
    if dest.exists():
        continue
    natural = di[i].tolist()
    if a.dataset == "hotpotqa":
        previous = read(PREV / "hotpot_new/public_results" / f"{i:05d}.json")
        assert previous["id"] == q["id"] and natural == previous["natural_pool"]
        pool = previous["pg_pool"]
        arms = dict(previous["arms"])
        sc, cost = rt.score512(q["query"], [corp[e]["text"] for e in natural])
        single = dict(zip(natural, map(float, sc)))
        trace = previous["quota_trace"]
        extension = previous["extension"]
        union = natural
    else:
        pg, initial = pg_pool(rt, q["query"], corp, sv, qv[i], natural)
        pool = pg["pool"]
        union = list(dict.fromkeys(pool + natural))
        sc, cost = rt.score512(q["query"], [corp[e]["text"] for e in union])
        single = dict(zip(union, map(float, sc)))
        quota, point, trace, audit = graph(corp, q["query"], pool, sv, qv[i], single, index)
        arms = dict(
            Dense_BGE_M3=natural[:20],
            Pointwise512_NoPG=sorted(natural, key=lambda e: (-single[e], natural.index(e)))[:20],
            PG_Pointwise512=sorted(pool, key=lambda e: (-single[e], pool.index(e)))[:20],
            PG_GraphPointwise=point,
            PG_GraphQuotaTop10=quota,
        )
        extension = len(pg["branch"])
    arms["MMR"] = mmr(natural, single, sv)
    arms["HopRAG_StaticArrival_Style"] = hop_style(natural, ds[i], tp, arrivals, nt, corp)
    for ids in arms.values():
        assert len(ids) == len(set(ids)) == 20
    assert len(pool) == len(set(pool)) == 200 and extension <= 80
    np.savez_compressed(
        D / "score_cache" / f"{i:05d}.npz",
        ids=np.array(union),
        single512=np.array([single[e] for e in union], np.float32),
    )
    write(
        dest,
        dict(
            id=q["id"],
            natural_pool=natural,
            pg_pool=pool,
            arms=arms,
            quota_trace=trace,
            extension=extension,
            cost=cost,
            gold_read=False,
            previous_five_arms_unchanged=a.dataset == "hotpotqa",
        ),
    )
    if i % 25 == 0:
        print("SEVEN_ARM_NEW_TRANSFER", a.dataset, i, N, round(time.time() - begin, 1), flush=True)
assert len(list(out.glob("*.json"))) == N
write(
    D / "inference_status.json",
    dict(
        status="COMPLETE_FROZEN_SEVEN_ARM_TRANSFER",
        N=N,
        dataset=a.dataset,
        labels_read=False,
        target_fitting=False,
        new_weight_updates=0,
        frozen_graph_policy_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
        seconds=time.time() - begin,
        Hotpot_original_five_methods_reused=a.dataset == "hotpotqa",
    ),
)
