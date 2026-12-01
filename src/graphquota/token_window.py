"""Exact sentence-token coverage for the existing claim/evidence pair serializer."""
from functools import lru_cache


class TokenWindow:
    def __init__(self, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self._sentences = {}
        self._serialized = {}
        self.separator = tokenizer.encode(" [SEP] ", add_special_tokens=False)
        if self.separator != [tokenizer.sep_token_id]:
            raise ValueError("Existing literal[SEP] serializer required")

    def sentence_tokens(self, text):
        if text not in self._sentences:
            self._sentences[text] = self.tokenizer.encode(text, add_special_tokens=False)
        return self._sentences[text]

    def inspect(self, claim, ids, texts):
        ids = list(map(int, ids))
        key = tuple(ids)
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate evidence ID")
        if key not in self._serialized:
            full = []
            spans = []
            for slot, e in enumerate(ids):
                if slot:
                    full += self.separator
                tokens = self.sentence_tokens(texts[e])
                start = len(full)
                full += tokens
                spans.append((e, slot, start, len(full)))
            text = " [SEP] ".join(texts[e] for e in ids)
            actual = self.tokenizer.encode(text, add_special_tokens=False)
            if actual != full:
                raise ValueError("Sentence-token concatenation does not match actual serializer")
            self._serialized[key] = (text, full, spans)
        text, full, spans = self._serialized[key]
        encoded = self.tokenizer(
            claim,
            text,
            padding=False,
            truncation=True,
            max_length=self.max_length,
            return_token_type_ids=True,
        )
        tokens = encoded["input_ids"]
        types = encoded["token_type_ids"]
        positions = [i for i, t in enumerate(types) if t == 1]
        if not positions or positions != list(range(positions[0], len(tokens))):
            raise ValueError("Unexpected pair segment template")
        segment = [tokens[i] for i in positions]
        if segment[-1] != self.tokenizer.sep_token_id:
            raise ValueError("Missing final pair separator")
        prefix = segment[:-1]
        if prefix != full[: len(prefix)]:
            raise ValueError("Actual truncated evidence is not the asserted exact prefix")
        visible = []
        for e, slot, start, end in spans:
            kept = max(0, min(end, len(prefix)) - start)
            visible.append(
                {
                    "id": e,
                    "slot": slot,
                    "tokens": end - start,
                    "kept_tokens": kept,
                    "full": end > start and end <= len(prefix),
                    "partial": start < len(prefix) < end,
                    "zero": start >= len(prefix),
                    "evidence_token_start": start,
                    "evidence_token_end": end,
                    "pair_token_start": positions[0] + start,
                    "pair_token_end": positions[0] + end,
                }
            )
        return {
            "input_ids": tokens,
            "input_token_count": len(tokens),
            "evidence_tokens_kept": len(prefix),
            "evidence_tokens_full": len(full),
            "sentences": visible,
            "visible_ids": [r["id"] for r in visible if r["full"]],
            "prefix_alignment_verified": True,
        }
