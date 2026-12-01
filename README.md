# GraphQuota: Title-Graph Quota Retrieval and Protected-Prefix Ordering for Multi-Hop QA

Official implementation of **GraphQuota**, a budget-constrained multi-hop passage assembly and prefix serialization framework evaluated across **HotpotQA**, **2WikiMultihopQA**, and **MuSiQue**.

## Overview

In multi-hop question answering under tight reader context budgets (`K in {2, 5, 10, 20}`), score-only reranking and unconstrained personalized PageRank (`PPR`) frequently crowd top positions with single-hop passages from dominant entity pages while stranding lower-scoring bridge passages outside the reader prefix. **GraphQuota** addresses this bottleneck without target-dataset tuning:

1. **Provenance-Guided Pool Refresh (`PG-RBA`)**: Expands the initial 200-passage dense candidate pool (`BAAI/bge-m3`) via literal article-title mentions in the query and initial shortlist while penalizing surface redundancy.
2. **In-Pool Title-Graph Propagation & Dual-Chain Quota Assembly**: Constructs an exact Aho--Corasick title-mention graph over the 200-passage pool, combines fused dense/cross-encoder relevance (`0.75`) with normalized Personalized PageRank (`0.25 * sqrt(PPR / max_PPR)`, `restart = 0.3`), and allocates explicit child-bridge quotas (`anchors = 3`, `quota = 1`) into a 20-passage working set (`|S| = 20`).
3. **Deficit-Gated Ordering & Hard Top-10 Quota Protection**: Applies deficit-gated chain interleaving (`drop = 2.984375`) followed by deterministic `preserve_quota_prefix` serialization, strictly preserving `S_20` membership and the top-2 lead anchors while guaranteeing all selected anchor--child quota pairs reside within the `Top-10` prefix.
4. **Frozen Reader Evaluation & Factorial Attribution**: Evaluates assembled prefixes across `K in {2, 5, 10, 20}` with a frozen `Qwen/Qwen2.5-7B-Instruct` reader (`EM`, `F1`, and `Gold-Supported EM`) alongside 10 same-pool baselines and 4 factorial controls (`PG_Pointwise512`, `MMR`, `Title Dedup`, `Coverage Greedy`, `InPool PPR`, `BEVERS PathProduct`, `PG_GraphPointwise`, `Semantic Quota`).

## Repository Structure

```text
GraphQuota/
├── configs/
│   ├── graphquota_frozen_policy.json     # Source-calibrated graph & deficit-ordering hyperparameters
│   ├── reader_evaluation_protocol.json   # Frozen Qwen2.5-7B-Instruct reader & multi-budget protocol
│   └── baseline_hyperparameters.json     # MMR and static-arrival baseline parameters
├── src/graphquota/
│   ├── assemblers.py                     # GraphQuota, Top-10 quota serialization, and 14 same-pool controls
│   ├── evidence_chain_ordering.py        # TitleGraphIndex, Personalized PageRank, dual_chain_state & prefix ordering
│   ├── passage_chain_assembly.py         # 512-token windowing, focused anchors, and fused passage scoring
│   ├── pg_rba.py                         # Provenance-guided bounded pool acquisition
│   ├── retrieval.py                      # BGE-M3 dense retrieval interface
│   ├── jce_features.py                   # Cross-encoder batch scoring helpers
│   └── token_window.py                   # Token budget window utilities
├── scripts/                              # End-to-end dataset prep, graph inference, factorial controls, reader & timing CLI
└── tests/                                # Unit tests for title-graph indexing, quota invariants, and baselines
```

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

Verify all structural invariants and same-pool baseline assemblers via `pytest`:

```bash
pytest -q
```

## Running Experiments

1. **Dataset Preparation (`HotpotQA`, `2WikiMultihopQA`, `MuSiQue`)**:
   ```bash
   python scripts/download_multihop_datasets.py
   python scripts/prepare_transfer_cohorts.py
   ```
2. **Title-Graph Calibration, Inference & Top-10 Quota Serialization**:
   ```bash
   python scripts/run_title_graph_pipeline.py --stage infer --previous ./workspace/bridge_cache --source ./src --output ./workspace/graphquota
   python scripts/enforce_top10_quota.py
   python scripts/validate_graph_invariants.py --work ./workspace/graphquota/graph_quota_top10
   ```
3. **Same-Pool Baselines & Factorial Controls**:
   ```bash
   python scripts/run_same_pool_controls.py --data-dir ./workspace/data/hotpotqa --vectors-dir ./workspace/vectors/hotpotqa --cache-dir ./workspace/cache/hotpotqa --output-dir ./workspace/controls/hotpotqa
   ```
4. **Downstream Frozen Reader (`Qwen2.5-7B-Instruct`) & Latency Benchmarks**:
   ```bash
   python scripts/run_frozen_reader_qa.py --root ./workspace/qa_eval
   python scripts/benchmark_cpu_kernels.py
   python scripts/benchmark_ce512_latency.py
   ```

## License

Released under the [MIT License](LICENSE).
