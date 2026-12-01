"""Frozen graph transfer on project-unseen questions. No label file access."""
import os, sys, json, hashlib, time, gc, ast

os.environ.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
from pathlib import Path
import numpy as np, torch, faiss, ahocorasick
from transformers import AutoTokenizer, AutoModelForSequenceClassification

W = Path("./workspace/hotpot")
D = W / "hotpot_new"
R = Path("./workspace")
OLD = Path("./workspace/dense_cache")
B = Path("./workspace/bridge_cache")
P = Path("./workspace/graphquota")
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
protocol = read(W / "protocol.json")
frozen = P / "graph_quota_top10/external_graph_frozen_policy.json"
policy = read(frozen)
assert policy["graph_selected"]["joint_weight"] == 0 and policy["graph_selected"]["mode"] == "quota"
cfg = PGRBAConfig(
    use_dynamic_quota=True, use_complementary_merge=True, allow_inpool_page_sents=True
)
tree = ast.parse((P / "code/external_title_graph.py").read_text())
nodes = [
    n
    for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name in ["links_for", "context", "graph_state", "ordered"]
]
assert len(nodes) == 4
exec(compile(ast.Module(body=nodes, type_ignores=[]), "frozen_graph_functions", "exec"))


class Runtime:
    def __init__(self):
        base = "BAAI/bge-reranker-v2-m3"
        self.tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
        self.tok.model_max_length = 10 ** 9
        self.enc = (
            AutoModelForSequenceClassification.from_pretrained(
                base, local_files_only=True, torch_dtype=torch.bfloat16
            )
            .eval()
            .cuda()
        )
        for p in self.enc.parameters():
            p.requires_grad_(False)

    def score512(self, query, texts):
        windows = []
        parents = []
        for i, t in enumerate(texts):
            part = joint_token_windows(self.tok, query, t, "", max_length=512, anchor_max_tokens=80)
            windows.extend(part)
            parents.extend([i] * len(part))
        logits = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(windows), 16):
                bt = self.tok.pad(
                    [x["encoded"] for x in windows[start : start + 16]],
                    padding="max_length",
                    max_length=512,
                    return_tensors="pt",
                )
                z = self.enc(
                    **{k: v.cuda() for k, v in bt.items()},
                    output_hidden_states=True,
                    return_dict=True,
                )
                logits.extend(z.logits.float().reshape(-1).cpu().numpy())
        out = np.full(len(texts), -np.inf, np.float32)
        for i, z in zip(parents, logits):
            out[i] = max(out[i], z)
        return (
            out,
            dict(
                jobs=len(texts),
                calls=len(windows),
                tokens=sum(len(x["encoded"]["input_ids"]) for x in windows),
                padded_tokens=512 * len(windows),
            ),
        )


def pg_pool(rt, query, corp, sv, qv, natural):
    sc, _ = encode_pairs(rt.enc, rt.tok, query, [corp[e]["text"] for e in natural], torch)
    score = dict(zip(natural, map(float, sc)))
    initial = sorted(natural, key=lambda e: (-score[e], natural.index(e)))[:20]
    titles = list(dict.fromkeys(x["title"] for x in corp))
    ti = {t: i for i, t in enumerate(titles)}
    ps = {i: [] for i in range(len(titles))}
    for e, r in enumerate(corp):
        ps[ti[r["title"]]].append(e)
    pv = np.stack([normalize(sv[ps[i]].mean(0)) for i in range(len(titles))])
    matcher = ahocorasick.Automaton()
    keys = {}
    for pid, title in enumerate(titles):
        nt = normalized_title(title)
        if sum(c.isalnum() for c in nt) >= 2:
            keys.setdefault(nt, []).append(pid)
    for nt, pp in keys.items():
        matcher.add_word(nt, (nt, pp))
    matcher.make_automaton()
    prov = {}
    for pos, text in enumerate([query] + [corp[e]["text"] for e in initial]):
        for _, (nt, pids) in matcher.iter(normalized_title(text)):
            for pid in pids:
                prov.setdefault(pid, set()).add(pos)
    pg = context_dense(
        qv,
        initial,
        natural,
        prov,
        pv,
        ps,
        sv,
        {i: str(i) for i in range(len(corp))},
        cfg,
        {e: score[e] for e in initial},
    )
    return pg, initial


def graph(corp, query, pool, sv, qv, single, index):
    dense = {e: float(sv[e] @ qv) for e in pool}
    c = context(query, corp, pool, single, dense, [], index)
    state, scores, trace = graph_state(c, policy["graph_selected"], [], [])
    ids = ordered(c, state, scores, policy["ordering_selected"])
    protected = {e for z in trace for e in [z["anchor"], *z["children"]]}
    ids, audit = preserve_quota_prefix(ids, protected)
    point = sorted(pool, key=lambda e: (-scores[e], pool.index(e)))[:20]
    return ids, point, trace, audit


# Replay native old inputs before a single new-query prediction is made.
rt = Runtime()
oldcorp = read(OLD / "external/hotpotqa/public_corpus.json")
oldq = read(OLD / "external/hotpotqa/public_queries.json")
sv = np.load(OLD / "external/hotpotqa/bge_m3/corpus_vectors.npy")
qv = np.load(OLD / "external/hotpotqa/bge_m3/query_vectors.npy")
di = np.load(OLD / "external/hotpotqa/bge_m3/dense_top200.npz")["ids"]
idx = TitleGraphIndex(oldcorp)
replay = []
for qi in [0, 499, 999]:
    pg, initial = pg_pool(rt, oldq[qi]["query"], oldcorp, sv, qv[qi], di[qi].tolist())
    expected = read(OLD / "external/hotpotqa/ours_zeroshot/rows" / f"{qi:05d}.json")
    assert pg["pool"] == expected["arms"]["Dense_PG_CoreLock2"]["pool"], "PG replay mismatch"
    sc, cost = rt.score512(oldq[qi]["query"], [oldcorp[e]["text"] for e in pg["pool"]])
    with np.load(B / "external_repaired/hotpotqa/actions" / f"{qi:05d}.npz") as z:
        assert z["pool"].tolist() == pg["pool"]
        err = float(np.max(np.abs(sc - z["single512"])))
        assert err < 1e-4, err
    ids, _, _, _ = graph(
        oldcorp,
        oldq[qi]["query"],
        pg["pool"],
        sv,
        qv[qi],
        dict(zip(pg["pool"], map(float, sc))),
        idx,
    )
    old = read(P / "graph_quota_top10/external_public/hotpotqa" / f"{qi:05d}.json")
    assert ids == old["arms"]["TitleGraph_Selected"], "graph replay mismatch"
    replay.append(
        dict(index=qi, PG_pool_exact=True, Graph_order_exact=True, max_single512_error=err)
    )
    print("NATIVE_FROZEN_GRAPH_REPLAY", qi, flush=True)
write(
    D / "native_replay.json",
    dict(
        status="PASS",
        queries=replay,
        gold_read=False,
        frozen_policy_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
    ),
)
del rt, idx, oldcorp, sv, qv
gc.collect()
torch.cuda.empty_cache()
queries = read(D / "public_queries.json")
corp = read(D / "public_corpus.json")
assert len(queries) == 500 and all(set(q) == {"id", "source_id", "query", "order"} for q in queries)
if not (D / "corpus_vectors.npy").exists():
    dense = BGEM3Encoder(
        "./workspace/huggingface/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181"
    )
    sv = dense.encode_corpus([x["text"] for x in corp], batch_size=32)
    qv = dense.encode_queries([x["query"] for x in queries], batch_size=32)
    faiss.normalize_L2(sv)
    faiss.normalize_L2(qv)
    np.save(D / "corpus_vectors.npy", sv)
    np.save(D / "query_vectors.npy", qv)
    del dense
    gc.collect()
    torch.cuda.empty_cache()
sv = np.load(D / "corpus_vectors.npy")
qv = np.load(D / "query_vectors.npy")
fi = faiss.IndexFlatIP(sv.shape[1])
fi.add(sv)
ds, di = fi.search(qv, 200)
np.savez_compressed(D / "dense_top200.npz", ids=di, scores=ds)
rt = Runtime()
index = TitleGraphIndex(corp)
out = D / "public_results"
out.mkdir(exist_ok=True)
begin = time.time()
for i, q in enumerate(queries):
    dest = out / f"{i:05d}.json"
    if dest.exists():
        continue
    natural = di[i].tolist()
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
    for state in arms.values():
        assert len(state) == len(set(state)) == 20
    write(
        dest,
        dict(
            id=q["id"],
            order=i,
            natural_pool=natural,
            pg_pool=pool,
            arms=arms,
            quota_trace=trace,
            quota_audit=audit,
            extension=len(pg["branch"]),
            cost=cost,
            gold_read=False,
        ),
    )
    if i % 25 == 0:
        print("NEW_HOTPOT_PUBLIC", i, len(queries), round(time.time() - begin, 1), flush=True)
assert len(list(out.glob("*.json"))) == 500
write(
    D / "inference_status.json",
    dict(
        status="COMPLETE_FROZEN_NEW_QUERY_INFERENCE",
        N=500,
        labels_read=False,
        weight_updates=0,
        frozen_policy_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
        cohort_sha256=hashlib.sha256((D / "public_queries.json").read_bytes()).hexdigest(),
        public_corpus_sha256=hashlib.sha256((D / "public_corpus.json").read_bytes()).hexdigest(),
        seconds=time.time() - begin,
    ),
)
print("NEW_HOTPOT_COMPLETE", flush=True)
