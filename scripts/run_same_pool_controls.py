"""Evaluate GraphQuota and same-pool factorial/baseline controls across multi-hop QA cohorts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import numpy as np

from graphquota import (
    AUXILIARY_CONTROLS,
    MAIN_METHODS,
    TitleGraphIndex,
    assemble_method,
    build_graph_context,
    fused_passage_scores,
    run_graphquota_top10,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run same-pool GraphQuota and baseline assemblers."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Cohort dataset directory containing public_corpus.json and public_queries.json",
    )
    parser.add_argument(
        "--vectors-dir",
        type=Path,
        required=True,
        help="Directory containing corpus_vectors.npy and query_vectors.npy",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        required=True,
        help="Directory containing per-query pool and single512 score caches",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for assembled rankings and timing",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    corpus = json.loads((args.data_dir / "public_corpus.json").read_text(encoding="utf-8"))
    queries = json.loads((args.data_dir / "public_queries.json").read_text(encoding="utf-8"))
    sv = np.load(args.vectors_dir / "corpus_vectors.npy", mmap_mode="r")
    qv = np.load(args.vectors_dir / "query_vectors.npy", mmap_mode="r")

    t0 = time.perf_counter()
    index = TitleGraphIndex(corpus)
    index_ms = (time.perf_counter() - t0) * 1000.0

    for i, q in enumerate(queries):
        out_path = args.output_dir / f"{i:05d}.json"
        if out_path.exists():
            continue
        with np.load(args.cache_dir / f"{i:05d}.npz") as z:
            pool = z["pool"].tolist()
            single = dict(zip(pool, map(float, z["single512"])))
        dense = {e: float(sv[e] @ qv[i]) for e in pool}
        ctx = build_graph_context(q["query"], corpus, pool, single, dense, [], index)
        pv = sv[pool]
        sim = pv @ pv.T
        full = run_graphquota_top10(ctx)

        outputs = {}
        details = {}
        for method in MAIN_METHODS + AUXILIARY_CONTROLS:
            ids, meta = assemble_method(method, ctx, sim=sim, precomputed=full)
            assert len(ids) == 20 and len(set(ids)) == 20 and set(ids) <= set(pool)
            outputs[method] = ids
            details[method] = meta

        out_path.write_text(
            json.dumps(
                {
                    "id": q["id"],
                    "index": i,
                    "pool": pool,
                    "arms": outputs,
                    "details": details,
                    "graph_index_ms": index_ms,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
