"""Fresh shared PG200 Single512 workload, not a reranking/model change."""
from pathlib import Path
import os, sys, json, time, hashlib, gc

os.environ.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
sys.dont_write_bytecode = True
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

ROOT = Path(__file__).resolve().parent
PROJECT = Path("./workspace")
sys.path.insert(0, str(PROJECT / "baseline_workspace/src"))
from graphquota.passage_chain_assembly import joint_token_windows

O = ROOT / "shared_ce512_benchmark"
O.mkdir(exist_ok=True)
read = lambda p: json.loads(p.read_text(encoding="utf8"))
base = Path("BAAI/bge-reranker-v2-m3")
tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
tok.model_max_length = 10 ** 9
model = (
    AutoModelForSequenceClassification.from_pretrained(
        base, local_files_only=True, torch_dtype=torch.bfloat16
    )
    .eval()
    .cuda()
)
for p in model.parameters():
    p.requires_grad_(False)
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
all_rows = []
summary = []
for ds in ["2wikimultihopqa", "hotpotqa", "musique"]:
    D = ROOT / "reader_public/New500" / ds
    corp = read(D / "public_corpus.json")
    q = read(D / "public_queries.json")
    chosen = sorted(
        q,
        key=lambda z: hashlib.sha256(
            ("CE_COST_20261029|" + ds + "|" + z["id"]).encode()
        ).hexdigest(),
    )[:108]
    rows = []
    for j, z in enumerate(chosen):
        r = read(
            Path("./workspace")
            / ds
            / f"{z['index']:05d}.json"
        )
        assert z["id"] == r["id"] and len(r["pool"]) == 200
        texts = [corp[e]["text"] for e in r["pool"]]
        torch.cuda.synchronize()
        begin = time.perf_counter()
        windows = []
        parents = []
        for i, text in enumerate(texts):
            ww = joint_token_windows(
                tok, z["query"], text, "", max_length=512, anchor_max_tokens=80
            )
            windows += ww
            parents.extend([i] * len(ww))
        tokenized = time.perf_counter()
        vals = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for a in range(0, len(windows), 16):
                batch = tok.pad(
                    [x["encoded"] for x in windows[a : a + 16]],
                    padding="max_length",
                    max_length=512,
                    return_tensors="pt",
                )
                logits = (
                    model(
                        **{k: v.cuda() for k, v in batch.items()},
                        output_hidden_states=True,
                        return_dict=True,
                    )
                    .logits.float()
                    .reshape(-1)
                    .cpu()
                    .numpy()
                )
                vals.extend(logits)
        score = np.full(200, -np.inf, np.float32)
        for parent, value in zip(parents, vals):
            score[parent] = max(score[parent], value)
        torch.cuda.synchronize()
        end = time.perf_counter()
        row = dict(
            dataset=ds,
            index=z["index"],
            id=z["id"],
            total_ms=1000 * (end - begin),
            tokenization_windows_ms=1000 * (tokenized - begin),
            pad_transfer_forward_pool_ms=1000 * (end - tokenized),
            passage_pairs=200,
            input_window_pairs=len(windows),
            GPU_forward_batches=(len(windows) + 15) // 16,
            actual_tokens=sum(len(x["encoded"]["input_ids"]) for x in windows),
            padded_tokens=512 * len(windows),
            max_error_vs_immutable_cache=float(
                np.max(np.abs(score - np.asarray(r["single"], np.float32)))
            ),
            fresh_scores_used_for_retrieval_or_QA=False,
        )
        if j >= 8:
            rows.append(row)
        if j % 25 == 0:
            print("SHARED_CE512", ds, j, round(end - begin, 3), flush=True)
    all_rows.extend(rows)
    s = dict(dataset=ds, N=100, warmup=8)
    for key in [
        "total_ms",
        "tokenization_windows_ms",
        "pad_transfer_forward_pool_ms",
        "input_window_pairs",
        "GPU_forward_batches",
        "actual_tokens",
        "padded_tokens",
    ]:
        v = [x[key] for x in rows]
        s[key] = dict(
            mean=float(np.mean(v)), p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95))
        )
    s["max_BF16_scalar_cache_difference"] = max(x["max_error_vs_immutable_cache"] for x in rows)
    summary.append(s)
    (O / "progress.json").write_text(
        json.dumps(dict(last_dataset=ds, rows=len(all_rows)), indent=2)
    )
(O / "results.json").write_text(
    json.dumps(
        dict(
            status="COMPLETE_REAL_FROZEN_CE_WORKLOAD",
            rows=all_rows,
            summary=summary,
            scope="Warm model, same frozen PG200 per question; real CPU window preparation plus GPU BF16 scoring. Excludes candidate acquisition, encoder loading and downstream Reader. Shared once by six operators, not six times.",
            source_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            base_path=str(base),
            GPU=torch.cuda.get_device_name(0),
            precision="BF16",
            batch=16,
            max_length=512,
            scores_changed_in_any_frozen_artifact=False,
            numeric_note="Different historical union batch membership can change BF16 logits. New scores are timing diagnostics only and never replace the frozen scores or rankings.",
            labels_read=False,
            training_updates=0,
        ),
        indent=2,
    )
)
print("SHARED_CE512_COMPLETE")
