"""Dynamic tensor padding that keeps the prepared assistant-only loss labels."""

from __future__ import annotations

from training.sft import IGNORE_INDEX, pad_features


class AssistantCollator:
    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8):
        if pad_token_id is None or pad_to_multiple_of < 1:
            raise ValueError("Padding needs a token ID and a positive alignment")
        self.pad_token_id = pad_token_id
        self.alignment = pad_to_multiple_of

    def __call__(self, records: list[dict]):
        import torch

        if not records:
            raise ValueError("Cannot collate an empty SFT batch")
        for row in records:
            ids, labels, mask = row["input_ids"], row["labels"], row["attention_mask"]
            if (len(ids) != len(labels) or len(ids) != len(mask) or not all(value == 1 for value in mask)
                    or not labels or labels[0] != IGNORE_INDEX or labels[-1] == IGNORE_INDEX):
                raise ValueError("Expected unpadded assistant-only encoded features")
            first = next(i for i, label in enumerate(labels) if label != IGNORE_INDEX)
            if labels[first:] != ids[first:]:
                raise ValueError("Supervised labels must equal the assistant suffix tokens")
        padded = pad_features(records, self.pad_token_id)
        right = (-len(padded["input_ids"][0])) % self.alignment
        pad = {"input_ids": self.pad_token_id, "attention_mask": 0, "labels": IGNORE_INDEX}
        return {key: torch.tensor([row + [pad[key]] * right for row in batch], dtype=torch.long)
                for key, batch in padded.items()}
