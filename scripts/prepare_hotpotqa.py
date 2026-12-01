"""Materialize a predeclared new-query cohort; separate supervision immediately."""
import hashlib, json, unicodedata, requests, time
from pathlib import Path

W = Path("./workspace/hotpot")
O = W / "hotpot_new"
OLD = Path("./workspace/dense_cache")
B = Path("./workspace/bridge_cache")
read = lambda p: json.loads(p.read_text())
protocol = read(W / "protocol.json")
assert protocol["training_updates"] == 0
norm = lambda s: "".join(unicodedata.normalize("NFKC", s).casefold().split())
rawpath = O / "original_dev.json"
receipt = []
if not rawpath.exists() and (O / "original_dev.parquet").exists():
    import pyarrow.parquet as pq

    pp = O / "original_dev.parquet"
    original = pq.read_table(pp).to_pylist()
    raw = []
    for x in original:
        c = x["context"]
        s = x["supporting_facts"]
        raw.append(
            dict(
                _id=x.get("_id", x.get("id")),
                question=x["question"],
                context=list(zip(c["title"], c["sentences"])),
                supporting_facts=list(zip(s["title"], s["sent_id"])),
            )
        )
    assert len(raw) > 5000
    rawpath.write_text(json.dumps(raw))
    (O / "download.json").write_text(
        json.dumps(
            dict(
                url="https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet",
                bytes=pp.stat().st_size,
                sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),
                route="downloaded on local host and transferred by SFTP",
                format="parquet canonicalized to original schema",
            )
        )
    )
if not rawpath.exists():
    for url in [
        "https://hotpotqa.s3.amazonaws.com/hotpot_dev_distractor_v1.json",
        "https://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json",
    ]:
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            raw = r.json()
            assert isinstance(raw, list) and len(raw) > 5000
            rawpath.write_bytes(r.content)
            (O / "download.json").write_text(
                json.dumps(
                    dict(
                        url=url, bytes=len(r.content), sha256=hashlib.sha256(r.content).hexdigest()
                    )
                )
            )
            break
        except Exception as e:
            receipt.append(dict(url=url, error=str(e)))
    else:
        import io, pyarrow.parquet as pq

        url = "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet"
        r = requests.get(url, timeout=180)
        r.raise_for_status()
        original = pq.read_table(io.BytesIO(r.content)).to_pylist()
        raw = []
        for x in original:
            c = x["context"]
            s = x["supporting_facts"]
            raw.append(
                dict(
                    _id=x.get("_id", x.get("id")),
                    question=x["question"],
                    context=list(zip(c["title"], c["sentences"])),
                    supporting_facts=list(zip(s["title"], s["sent_id"])),
                )
            )
        assert len(raw) > 5000
        rawpath.write_text(json.dumps(raw))
        (O / "download.json").write_text(
            json.dumps(
                dict(
                    url=url,
                    bytes=len(r.content),
                    sha256=hashlib.sha256(r.content).hexdigest(),
                    format="official HF parquet, canonicalized to original schema",
                    failed_endpoints=receipt,
                )
            )
        )
raw = read(rawpath)
old = read(OLD / "external/hotpotqa/public_queries.json")
source = [
    q
    for ds in ["hotpotqa", "musique"]
    for q in read(B / "external_train" / ds / "public_queries.json")
]
oldids = {str(q.get("source_id", q["id"])).split("::row")[0] for q in old}
excludedtexts = {norm(q["query"]) for q in old + source}
oldcontext = {r["title"] for r in read(OLD / "external/hotpotqa/public_corpus.json")}
sourcecontext = {
    r["title"]
    for ds in ["hotpotqa", "musique"]
    for r in read(B / "external_train" / ds / "public_corpus.json")
}
eligible = []
seen = set()
for r in raw:
    sid = str(r["_id"])
    t = norm(r["question"])
    if sid in oldids or t in excludedtexts or t in seen:
        continue
    seen.add(t)
    eligible.append(r)
seed = protocol["independent_hotpot"]["seed"]
eligible.sort(
    key=lambda r: hashlib.sha256((seed + str(r["_id"]) + norm(r["question"])).encode()).hexdigest()
)
chosen = eligible[:500]
assert len(chosen) == 500
queries = []
corp = []
lookup = {}
gold = []
for i, r in enumerate(chosen):
    sid = str(r["_id"])
    qs = dict(id=sid, source_id=sid, query=r["question"], order=i)
    queries.append(qs)
    for title, sentences in r["context"]:
        text = title + "\n" + "".join(sentences)
        if text not in lookup:
            lookup[text] = len(corp)
            corp.append(dict(id=len(corp), title=title, text=text))
    supports = sorted({str(x[0]) for x in r["supporting_facts"]})
    gold.append(
        dict(
            id=sid,
            supports=supports,
            old_eval_support_overlap=bool(set(supports) & oldcontext),
            source_support_overlap=bool(set(supports) & sourcecontext),
            public_context_disjoint=not bool(
                {x[0] for x in r["context"]} & (oldcontext | sourcecontext)
            ),
        )
    )
assert not ({q["id"] for q in queries} & oldids) and not (
    {norm(q["query"]) for q in queries} & excludedtexts
)
for name, data in [
    ("public_queries.json", queries),
    ("public_corpus.json", corp),
    ("supervision.json", gold),
]:
    (O / name).write_text(json.dumps(data, ensure_ascii=False))
(O / "cohort_receipt.json").write_text(
    json.dumps(
        dict(
            status="NEW_PROJECT_QUERY_COHORT_FROZEN",
            N=500,
            eligible_N=len(eligible),
            original_N=len(raw),
            corpus_N=len(corp),
            question_ID_overlap_old=0,
            normalized_question_overlap_old_and_source=0,
            seed=seed,
            selection_uses_supports=False,
            corpus_uses_support_flags=False,
            public_context_disjoint_N=sum(g["public_context_disjoint"] for g in gold),
            source_support_disjoint_N=sum(not g["source_support_overlap"] for g in gold),
            old_eval_support_disjoint_N=sum(not g["old_eval_support_overlap"] for g in gold),
            pretraining_exposure="unknown",
            protocol_sha256=hashlib.sha256((W / "protocol.json").read_bytes()).hexdigest(),
            files={
                n: hashlib.sha256((O / n).read_bytes()).hexdigest()
                for n in ["public_queries.json", "public_corpus.json", "supervision.json"]
            },
        ),
        indent=2,
    )
)
print("NEW_COHORT", len(queries), len(corp), flush=True)
