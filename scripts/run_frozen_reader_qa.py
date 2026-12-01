# coding: utf-8
"""One frozen Reader, one sealed prompt, all requested public retrieval arms.

Run on the GPU host after copying reader_public/, protocol.json and this file.
This file never reads answer/support/type annotations. Results are scored later.
"""
from pathlib import Path
import argparse, sys, os, json, hashlib, time, platform, collections

sys.dont_write_bytecode = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--model-path", type=Path)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    W = args.root.resolve()
    P = json.loads((W / "protocol.json").read_text(encoding="utf8"))
    cfg = P["reader"]
    if (W / "runtime_libs").exists():
        sys.path.insert(0, str(W / "runtime_libs"))
    O = W / "reader_run"
    O.mkdir(exist_ok=True)

    def write(name, x):
        (O / name).write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding="utf8")

    def digest(x):
        return hashlib.sha256(
            json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()

    reads = []

    def audit(event, arguments):
        if event != "open" or not arguments or not isinstance(arguments[0], (str, bytes)):
            return
        name = os.fsdecode(arguments[0]).replace("\\", "/")
        s = name.casefold()
        if "/supervision/" in s or any(
            x in s
            for x in [
                "answer_gold.json",
                "offline_metadata.json",
                "work2_",
                "2wikimultihopqa_dev.parquet",
                "musique_ans_v1.0_dev.jsonl",
                "hotpot_dev.parquet",
            ]
        ):
            raise AssertionError("Annotation read forbidden during QA: " + name)
        if str(W).replace("\\", "/").casefold() in s:
            reads.append(name)

    sys.addaudithook(audit)
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    import torch

    if not args.prepare_only:
        assert torch.cuda.is_available(), "CUDA host required; do not substitute a different Reader"
    modelpath = args.model_path
    if modelpath is None:
        patterns = (
            [
                "tokenizer*.json",
                "vocab.json",
                "merges.txt",
                "config.json",
                "special_tokens_map.json",
                "added_tokens.json",
            ]
            if args.prepare_only
            else ["*.json", "*.safetensors", "*.txt", "*.model"]
        )
        modelpath = Path(
            snapshot_download(
                cfg["model"],
                revision=cfg["revision"],
                cache_dir=W / "reader_cache",
                allow_patterns=patterns,
                ignore_patterns=["*.bin"],
            )
        )
    tokenizer = AutoTokenizer.from_pretrained(modelpath, trust_remote_code=False)
    sampling = dict(
        temperature=cfg["temperature"],
        top_p=cfg["top_p"],
        max_tokens=cfg["max_new_tokens"],
        seed=cfg["seed"],
    )
    unique = {}
    mapping = []
    corpus_receipts = []
    for d in sorted((W / "reader_public").glob("*/*")):
        cohort, ds = d.parent.name, d.name
        corp = json.loads((d / "public_corpus.json").read_text(encoding="utf8"))
        qs = json.loads((d / "public_queries.json").read_text(encoding="utf8"))
        qm = {z["id"]: z for z in qs}
        requests = json.loads((d / "qa_requests.json").read_text(encoding="utf8"))
        assert all(set(z) <= set(["id", "title", "text"]) for z in corp)
        assert all(set(z) == set(["id", "query", "index"]) for z in qs)
        for r in requests:
            q = qm[r["query_id"]]["query"]
            ids = r["passage_ids"]
            assert len(ids) == len(set(ids)) == r["K"]
            passages = "\n\n".join(f"Passage {j+1}:\n" + corp[e]["text"] for j, e in enumerate(ids))
            user = cfg["user_template"].format(numbered_public_passages=passages, question=q)
            messages = [
                dict(role="system", content=cfg["system_prompt"]),
                dict(role="user", content=user),
            ]
            tok = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            assert len(tok) + cfg["max_new_tokens"] <= cfg["max_model_len"], (
                "Reader overflow; no silent truncation",
                r["job_id"],
                len(tok),
            )
            key = digest(
                dict(model=cfg["model"], revision=cfg["revision"], sampling=sampling, input_ids=tok)
            )
            if key not in unique:
                unique[key] = dict(key=key, prompt_token_ids=tok)
            mapping.append(
                dict(
                    r,
                    cohort=cohort,
                    dataset=ds,
                    input_key=key,
                    input_tokens=len(tok),
                    all_requested_passages_untruncated=True,
                )
            )
        write(
            "prepare_progress.json",
            dict(last_cohort=cohort, last_dataset=ds, jobs=len(mapping), unique_inputs=len(unique)),
        )
    assert (
        len(mapping) == 43200
        and len({r["query_id"] + "|" + r["cohort"] + "|" + r["dataset"] for r in mapping}) == 1800
    )
    reference = W / "local_token_reference/job_map.jsonl"
    if reference.exists():
        ref = {
            z["job_id"]: (z["input_key"], z["input_tokens"])
            for z in map(json.loads, reference.read_text(encoding="utf8").splitlines())
        }
        assert len(ref) == len(mapping) and all(
            ref[z["job_id"]] == (z["input_key"], z["input_tokens"]) for z in mapping
        ), "Reader input IDs differ from sealed local preparation"
    with (O / "job_map.jsonl").open("w", encoding="utf8") as f:
        for r in mapping:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write(
        "input_receipt.json",
        dict(
            status="ALL_43200_PUBLIC_INPUTS_RENDERED",
            unique_inputs=len(unique),
            input_tokens_max=max(r["input_tokens"] for r in mapping),
            truncated_queries=0,
            labels_read=0,
            transformers_version=__import__("transformers").__version__,
            tokenizers_version=__import__("tokenizers").__version__,
            protocol_sha256=hashlib.sha256((W / "protocol.json").read_bytes()).hexdigest(),
            model=cfg,
        ),
    )
    if args.prepare_only:
        print("PREPARED", len(mapping), len(unique))
        sys.exit(0)
    from vllm import LLM, SamplingParams
    import vllm

    def file_sha(p):
        h = hashlib.sha256()
        with p.open("rb") as f:
            for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(b)
        return h.hexdigest()

    weights = {p.name: file_sha(p) for p in modelpath.glob("*.safetensors")}
    assert weights, "No frozen safetensors weights found"
    expected = json.loads((W / "reader_weights_expected.json").read_text(encoding="utf8"))
    assert (
        expected["revision"] == cfg["revision"] and weights == expected["sha256"]
    ), "Reader weights differ from the pinned official revision"
    receipt = dict(
        model=cfg["model"],
        revision=cfg["revision"],
        weights_sha256=weights,
        torch=torch.__version__,
        vllm=vllm.__version__,
        transformers=__import__("transformers").__version__,
        python=platform.python_version(),
        gpu=torch.cuda.get_device_name(0),
        backend="vllm",
        dtype="bfloat16",
        sampling=sampling,
        model_updates=0,
        prompt_trials=1,
    )
    old = O / "reader_freeze.json"
    if old.exists():
        assert (
            json.loads(old.read_text(encoding="utf8")) == receipt
        ), "Reader/engine changed during resumed evaluation"
    else:
        write("reader_freeze.json", receipt)
    llm = LLM(
        model=str(modelpath),
        tokenizer=str(modelpath),
        dtype="bfloat16",
        max_model_len=cfg["max_model_len"],
        gpu_memory_utilization=0.90,
        max_num_seqs=8,
        max_num_batched_tokens=8192,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=True,
        seed=cfg["seed"],
        trust_remote_code=False,
    )
    sp = SamplingParams(**sampling)
    predfile = O / "predictions.jsonl"
    done = {}
    if predfile.exists():
        for line in predfile.read_text(encoding="utf8").splitlines():
            z = json.loads(line)
            if z["input_key"] in done:
                assert done[z["input_key"]]["answer"] == z["answer"]
            done[z["input_key"]] = z
    todo = sorted((z for k, z in unique.items() if k not in done), key=lambda z: z["key"])
    t = time.perf_counter()
    chunk_rows = []
    with predfile.open("a", encoding="utf8") as f:
        for start in range(0, len(todo), 128):
            batch = todo[start : start + 128]
            bt = time.perf_counter()
            result = llm.generate(
                [{"prompt_token_ids": z["prompt_token_ids"]} for z in batch], sp, use_tqdm=False
            )
            elapsed = time.perf_counter() - bt
            for inp, out in zip(batch, result):
                assert out.prompt_token_ids == inp["prompt_token_ids"]
                answer = out.outputs[0]
                z = dict(
                    input_key=inp["key"],
                    answer=answer.text.strip(),
                    input_tokens=len(out.prompt_token_ids),
                    output_tokens=len(answer.token_ids),
                    finish_reason=answer.finish_reason,
                )
                f.write(json.dumps(z, ensure_ascii=False) + "\n")
                done[z["input_key"]] = z
            f.flush()
            os.fsync(f.fileno())
            chunk_rows.append(
                dict(
                    requests=len(batch),
                    seconds=elapsed,
                    prefill_tokens=sum(len(z["prompt_token_ids"]) for z in batch),
                    generated_tokens=sum(len(z.outputs[0].token_ids) for z in result),
                )
            )
            write(
                "progress.json",
                dict(
                    status="RUNNING",
                    unique_done=len(done),
                    unique_total=len(unique),
                    seconds_this_resume=time.perf_counter() - t,
                ),
            )
            print(
                "QA_READER", len(done), len(unique), round(time.perf_counter() - t, 1), flush=True
            )
    assert set(done) == set(unique)
    write(
        "runtime.json",
        dict(
            resume_chunks=chunk_rows,
            seconds_this_resume=time.perf_counter() - t,
            scope="GPU Reader inference after model load; chunk throughput, not batch1 online latency. Input dedup/prefix-cache reuse disclosed.",
        ),
    )
    write(
        "status.json",
        dict(
            status="COMPLETE_FROZEN_READER",
            jobs=len(mapping),
            unique_predictions=len(done),
            label_reads=0,
            opened_task_files=sorted(set(reads)),
            model_weight_sha256=weights,
            prompt_changes=0,
        ),
    )
    print("ALL_QA_COMPLETE", len(mapping), len(done), flush=True)


if __name__ == "__main__":
    main()
