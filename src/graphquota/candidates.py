from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Union


@dataclass
class Candidate:
    claim_id: int
    evidence_id: str
    text: str
    source_ranks: dict[str, int] = field(default_factory=dict)
    source_scores: dict[str, float] = field(default_factory=dict)


def merge_candidates(candidate_groups: Iterable[Iterable[Candidate]]) -> list[Candidate]:
    """Union retriever results while retaining every source rank and score."""
    merged: dict[tuple[int, str], Candidate] = {}
    order: list[tuple[int, str]] = []
    for group in candidate_groups:
        for candidate in group:
            key = (candidate.claim_id, candidate.evidence_id)
            if key not in merged:
                merged[key] = Candidate(
                    claim_id=candidate.claim_id,
                    evidence_id=candidate.evidence_id,
                    text=candidate.text,
                    source_ranks=dict(candidate.source_ranks),
                    source_scores=dict(candidate.source_scores),
                )
                order.append(key)
            else:
                current = merged[key]
                current.source_ranks.update(candidate.source_ranks)
                current.source_scores.update(candidate.source_scores)
                if not current.text and candidate.text:
                    current.text = candidate.text
    return [merged[key] for key in order]


def write_candidates(path: Union[str, Path], candidates: Iterable[Candidate]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for candidate in candidates:
            handle.write(json.dumps(asdict(candidate), ensure_ascii=False) + "\n")


def read_candidates(path: Union[str, Path]) -> Iterator[Candidate]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield Candidate(**json.loads(line))
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid candidate at {path}:{line_number}") from exc


def read_complete_candidate_groups(
    path: Union[str, Path], requested_claim_ids: set[int], *, source: str, top_k: int,
) -> dict[int, list[Candidate]]:
    """Recover complete rank-1..k groups from an interrupted JSONL output.

    An abrupt shutdown may leave only the final JSONL row truncated. That row
    and every incomplete claim group are discarded; earlier corruption remains
    a hard error.
    """
    source_path = Path(path)
    grouped: dict[int, list[Candidate]] = defaultdict(list)
    lines = source_path.read_text(encoding="utf-8").splitlines()
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            candidate = Candidate(**json.loads(line))
        except (TypeError, json.JSONDecodeError) as exc:
            if line_number == len(lines):
                break
            raise ValueError(f"Invalid candidate at {source_path}:{line_number}") from exc
        if candidate.claim_id in requested_claim_ids:
            grouped[candidate.claim_id].append(candidate)

    completed = {}
    expected_ranks = list(range(1, top_k + 1))
    for claim_id, group in grouped.items():
        ranks = sorted(candidate.source_ranks.get(source, -1) for candidate in group)
        evidence_ids = {candidate.evidence_id for candidate in group}
        if ranks == expected_ranks and len(evidence_ids) == top_k:
            completed[claim_id] = sorted(
                group, key=lambda candidate: candidate.source_ranks[source]
            )
    return completed
