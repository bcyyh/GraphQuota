"""Acquire public full development distributions; no sampling by labels."""
from pathlib import Path
import requests, hashlib, json, concurrent.futures, time

T = Path(__file__).parent
out = T / "raw"
out.mkdir(exist_ok=True)
jobs = [
    (
        "2wikimultihopqa_dev.parquet",
        "https://huggingface.co/datasets/xanhho/2WikiMultihopQA/resolve/main/dev.parquet",
    ),
    (
        "musique_ans_v1.0_dev.jsonl",
        "https://huggingface.co/datasets/voidful/MuSiQue/resolve/main/musique_ans_v1.0_dev.jsonl",
    ),
]


def one(job):
    name, url = job
    p = out / name
    t = time.time()
    if not p.exists():
        with requests.get(url, stream=True, timeout=(30, 180)) as r:
            r.raise_for_status()
            with p.with_suffix(p.suffix + ".part").open("wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk:
                        f.write(chunk)
            p.with_suffix(p.suffix + ".part").rename(p)
    receipt = dict(
        file=name,
        url=url,
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        bytes=p.stat().st_size,
        seconds=time.time() - t,
        official_definition="https://github.com/Alab-NII/2wikimultihop"
        if "2wiki" in name
        else "https://github.com/StonyBrookNLP/musique",
        transport="author HF mirror"
        if "2wiki" in name
        else "MuSiQue v1.0 distribution mirror; validate canonical records against old overlapping source IDs",
    )
    (out / (name + ".receipt.json")).write_text(json.dumps(receipt, indent=2), encoding="utf8")
    print(json.dumps(receipt), flush=True)


with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(one, jobs))
