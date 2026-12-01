"""Canonicalize full public dev distributions and commit label-blind hash cohorts."""
from pathlib import Path
import json, hashlib, unicodedata
import pyarrow.parquet as pq

R = Path(r"D:\workspace")
J = R / "output/transfer_eval_20261027_v1"
T = Path(__file__).parent
OLD = R / "output/official_twoway_20261024_v1/server_run"
B = R / "output/bridge_ra_20261025_v1/server_run"
PREV = R / "output/validation_followup_20261027_v1"
read = lambda p: json.loads(p.read_text(encoding="utf8"))
write = lambda p, x: p.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding="utf8")
norm = lambda s: "".join(unicodedata.normalize("NFKC", s).casefold().split())
bp = dict(
    MMR=dict(
        lambda_relevance=0.8,
        relevance="normalized frozen Single512 on natural BGE200",
        redundancy="max dense cosine to selected set",
        first="highest Single512",
        selection="unchanged CFEVER-frozen lambda, no new dataset fitting",
    ),
    HopRAG_StaticArrival_Style=dict(
        weight=0.25,
        relevance="normalized Dense_BGE_M3 cosine on natural200",
        arrival="distinct natural dense Top20 sources whose public text mentions candidate page title; same original static adapter",
        original_HopRAG=False,
    ),
    new_target_parameters_selected=0,
)
write(J / "new_baseline_policy.json", bp)
sourceq = [
    q
    for ds in ["hotpotqa", "musique"]
    for q in read(B / "external_train" / ds / "public_queries.json")
]
oldq = {
    ds: read(OLD / "external" / ds / "public_queries.json")
    for ds in ["hotpotqa", "2wikimultihopqa", "musique"]
}
excluded = {
    norm(q["query"])
    for q in sourceq + sum(oldq.values(), []) + read(PREV / "hotpot_new/public_queries.json")
}
sourcepages = {
    p["title"]
    for ds in ["hotpotqa", "musique"]
    for p in read(B / "external_train" / ds / "public_corpus.json")
}
seed = "validation_followup_20261027_v1"
receipts = []
for ds in ["2wikimultihopqa", "musique"]:
    out = J / "new_transfer" / ds
    out.mkdir(parents=True, exist_ok=True)
    rawfile = (
        T
        / "raw"
        / (
            "2wikimultihopqa_dev.parquet"
            if ds == "2wikimultihopqa"
            else "musique_ans_v1.0_dev.jsonl"
        )
    )
    if ds == "2wikimultihopqa":
        rows = pq.read_table(rawfile).to_pylist()
        raw = []
        for r in rows:
            c = r["context"]
            sf = r["supporting_facts"]
            c = json.loads(c) if isinstance(c, str) else c
            sf = json.loads(sf) if isinstance(sf, str) else sf
            ctx = list(zip(c["title"], c["sentences"])) if isinstance(c, dict) else c
            facts = list(zip(sf["title"], sf["sent_id"])) if isinstance(sf, dict) else sf
            raw.append(
                dict(
                    id=str(r.get("_id", r.get("id"))),
                    question=r["question"],
                    context=ctx,
                    supporting_facts=facts,
                )
            )
    else:
        raw = [json.loads(x) for x in rawfile.read_text(encoding="utf8").splitlines() if x.strip()]
    oldids = {str(q["source_id"]).split("::row")[0] for q in oldq[ds]}
    oldpages = {p["title"] for p in read(OLD / "external" / ds / "public_corpus.json")}
    seen = set()
    eligible = []
    for r in raw:
        sid = str(r["id"])
        key = norm(r["question"])
        if sid in oldids or key in excluded or key in seen:
            continue
        seen.add(key)
        eligible.append(r)
    eligible.sort(
        key=lambda r: hashlib.sha256(
            (seed + str(r["id"]) + norm(r["question"])).encode()
        ).hexdigest()
    )
    N = min(500, len(eligible))
    assert N > 0 and (N == 500 or ds == "musique")
    chosen = eligible[:N]
    corp = []
    lookup = {}
    queries = []
    supervision = []
    context_audit = []
    for i, r in enumerate(chosen):
        sid = str(r["id"])
        queries.append(dict(id=sid, source_id=sid, query=r["question"], order=i))
        if ds == "musique":
            passages = [
                (p["title"], p["title"] + "\n" + p["paragraph_text"]) for p in r["paragraphs"]
            ]
            supports = sorted(
                {
                    p["title"] + "\n" + p["paragraph_text"]
                    for p in r["paragraphs"]
                    if p["is_supporting"]
                }
            )
            titles = sorted({p["title"] for p in r["paragraphs"] if p["is_supporting"]})
            unit = "exact_title_newline_paragraph"
        else:
            passages = [(t, t + "\n" + "".join(ss)) for t, ss in r["context"]]
            supports = sorted({str(x[0]) for x in r["supporting_facts"]})
            titles = supports
            unit = "support_title_set"
        for title, text in passages:
            if text not in lookup:
                lookup[text] = len(corp)
                corp.append(dict(id=len(corp), title=title, text=text))
        cp = sorted({t for t, x in passages})
        disjoint = not bool(set(cp) & (oldpages | sourcepages))
        supervision.append(
            dict(
                id=sid,
                supports=supports,
                support_titles=titles,
                public_context_disjoint=disjoint,
                old_eval_support_overlap=bool(set(titles) & oldpages),
                source_support_overlap=bool(set(titles) & sourcepages),
            )
        )
        context_audit.append(dict(id=sid, context_titles=cp, public_context_disjoint=disjoint))
    assert not ({q["id"] for q in queries} & oldids) and not (
        {norm(q["query"]) for q in queries} & excluded
    )
    for name, obj in [
        ("public_queries.json", queries),
        ("public_corpus.json", corp),
        ("supervision.json", dict(unit=unit, queries=supervision)),
        ("public_context_audit.json", context_audit),
        ("sampling_public_all.json", [dict(id=str(r["id"]), query=r["question"]) for r in raw]),
    ]:
        write(out / name, obj)
    receipt = dict(
        dataset=ds,
        N=N,
        original_N=len(raw),
        eligible_unique_N=len(eligible),
        corpus_N=len(corp),
        public_context_disjoint_N=sum(x["public_context_disjoint"] for x in supervision),
        source_support_disjoint_N=sum(not x["source_support_overlap"] for x in supervision),
        old_eval_support_disjoint_N=sum(not x["old_eval_support_overlap"] for x in supervision),
        question_ID_overlap=0,
        normalized_question_overlap=0,
        sampling_seed=seed,
        sampling_uses_labels=False,
        corpus_uses_support_filter=False,
        unit=unit,
        original_source=read(rawfile.with_suffix(rawfile.suffix + ".receipt.json")),
        pretraining_exposure="unknown",
        not_full_wikipedia=True,
        exclusion_includes_old_all3_datasets_and_prior_hotpot500=True,
        files={
            n: hashlib.sha256((out / n).read_bytes()).hexdigest()
            for n in ["public_queries.json", "public_corpus.json", "supervision.json"]
        },
    )
    write(out / "cohort_receipt.json", receipt)
    receipts.append(receipt)
    print(
        "COHORT_COMMITTED",
        json.dumps({k: v for k, v in receipt.items() if k not in ["files", "original_source"]}),
        flush=True,
    )
write(J / "new_cohorts_committed.json", receipts)
