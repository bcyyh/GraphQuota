"""Label-free bridge planning and frozen pair encoding, before MER selection."""
import numpy as np
from .pg_rba import normalized_title


def bridge_plan(scores, state, outs, ins, pool, evidence_ids, provenance):
    state = list(map(int, state))
    scores = np.asarray(scores)
    if len(pool) != 200 or len(set(state)) != 20 or len(outs) != 2560 or len(set(ins)) != 128:
        raise ValueError("Fixed200/20/2560/128 interface required")
    positions = {e: i for i, e in enumerate(pool)}
    pages = [normalized_title(evidence_ids[e].rsplit("::", 1)[0]) for e in pool]
    bridges = np.full(200, -1, np.int64)
    origin_counts = np.zeros(200, np.int64)
    for incoming in set(map(int, ins)):
        # A page represented twice inS20 cannot be absent from any retained19.
        if sum(pages[s] == pages[incoming] for s in state) > 1:
            continue
        origins = [
            positions[e]
            for e in provenance.get(pool[incoming], {}).get("bridge_ids", ())
            if e in positions and positions[e] in state and pages[positions[e]] != pages[incoming]
        ]
        if origins:
            origins = sorted(set(origins), key=lambda k: (-float(scores[k]), k))
            bridges[incoming] = origins[0]
            origin_counts[incoming] = len(origins)
    active = np.zeros(2560, bool)
    for j, (out, incoming) in enumerate(zip(outs, ins)):
        bridge = bridges[incoming]
        active[j] = (
            bridge >= 0
            and bridge != out
            and not any(pages[s] == pages[incoming] for s in state if s != out)
        )
    return bridges, origin_counts, active


def encode_pairs(encoder, tokenizer, query, seconds, torch, max_length=192):
    encoded = tokenizer(
        [query] * len(seconds),
        seconds,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    logits = []
    hidden = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(seconds), 16):
            result = encoder(
                **{k: v[start : start + 16].cuda() for k, v in encoded.items()},
                output_hidden_states=True,
                return_dict=True
            )
            logits.append(result.logits.float().reshape(-1).cpu().numpy())
            hidden.append(result.hidden_states[-1][:, 0].float().cpu().numpy().astype(np.float16))
    return np.concatenate(logits), np.concatenate(hidden)


def encoding_coverage(tokenizer, query, bridges, incomings, max_length=192):
    seconds = [b + " " + s for b, s in zip(bridges, incomings)]
    full = tokenizer([query] * len(seconds), seconds, truncation=False)
    sizes = np.asarray([len(v) for v in full["input_ids"]], np.int64)
    kept = np.full(len(seconds), -1, np.int64)
    if tokenizer.is_fast:
        short = tokenizer(
            [query] * len(seconds),
            seconds,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
        )
        for i, bridge in enumerate(bridges):
            kept[i] = sum(
                seq == 1 and offset[1] > len(bridge) + 1
                for seq, offset in zip(short.sequence_ids(i), short["offset_mapping"][i])
            )
    return sizes, kept
