"""Nạp dữ liệu, chuẩn hóa văn bản, xây dựng Vocabulary và DataLoader cho small-PhoMT."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable, Sequence
import unicodedata

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]


def normalize_and_tokenize(text: str | None) -> list[str]:
    if not text:
        return []
    cleaned = text.replace("\ufeff", "")
    cleaned = unicodedata.normalize("NFC", cleaned).lower()
    return cleaned.split()


def _extract_pair(item: dict[str, Any]) -> tuple[str, str]:
    src_text = item.get("english") or item.get("en") or item.get("src") or ""
    tgt_text = item.get("vietnamese") or item.get("vi") or item.get("tgt") or ""
    return src_text, tgt_text


def load_phomt_split(file_path: Path | str, max_words: int) -> list[dict[str, Any]]:
    path = Path(file_path)
    with path.open("r", encoding="utf-8-sig") as fp:
        raw_items = json.load(fp)

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        raw_src, raw_tgt = _extract_pair(item)
        src_tokens = normalize_and_tokenize(raw_src)
        tgt_tokens = normalize_and_tokenize(raw_tgt)

        if not (1 <= len(src_tokens) <= max_words and 1 <= len(tgt_tokens) <= max_words):
            continue

        rows.append(
            {
                "id": item.get("id", idx),
                "src": src_tokens,
                "tgt": tgt_tokens,
                "src_text": " ".join(src_tokens),
                "ref_text": " ".join(tgt_tokens),
            }
        )
    return rows


class Vocabulary:
    """Ánh xạ hai chiều giữa token và index với các special token cố định."""

    def __init__(self, tokens: Iterable[str] | None = None) -> None:
        self.itos: list[str] = list(SPECIAL_TOKENS)
        self.stoi: dict[str, int] = {tok: idx for idx, tok in enumerate(self.itos)}
        if tokens is not None:
            for tok in tokens:
                if tok not in self.stoi:
                    self.stoi[tok] = len(self.itos)
                    self.itos.append(tok)

    @classmethod
    def build(
        cls,
        corpus: Iterable[Sequence[str]],
        vocab_limit: int = 10000,
        min_freq: int = 2,
    ) -> "Vocabulary":
        counts: Counter[str] = Counter()
        for seq in corpus:
            counts.update(seq)

        eligible = [
            (tok, freq)
            for tok, freq in counts.items()
            if freq >= min_freq and tok not in SPECIAL_TOKENS
        ]
        eligible.sort(key=lambda pair: (-pair[1], pair[0]))

        max_regular = max(0, vocab_limit - len(SPECIAL_TOKENS))
        selected_tokens = [tok for tok, _ in eligible[:max_regular]]
        return cls(selected_tokens)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: Sequence[str]) -> list[int]:
        return [self.stoi.get(tok, UNK_ID) for tok in tokens]

    def decode_tokens(
        self,
        ids: Sequence[int],
        stop_at_eos: bool = True,
        include_eos: bool = False,
    ) -> list[str]:
        tokens: list[str] = []
        for idx in ids:
            token_id = int(idx)
            if token_id == EOS_ID:
                if include_eos:
                    tokens.append(self.itos[EOS_ID])
                if stop_at_eos:
                    break
                continue
            if token_id in (PAD_ID, BOS_ID):
                continue
            if 0 <= token_id < len(self.itos):
                tokens.append(self.itos[token_id])
            else:
                tokens.append(self.itos[UNK_ID])
        return tokens

    def decode(self, ids: Sequence[int], stop_at_eos: bool = True) -> str:
        return " ".join(self.decode_tokens(ids, stop_at_eos=stop_at_eos, include_eos=False))


class TranslationDataset(Dataset):

    def __init__(
        self,
        rows: list[dict[str, Any]],
        src_vocab: Vocabulary,
        tgt_vocab: Vocabulary,
    ) -> None:
        self.rows = rows
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        src_ids = self.src_vocab.encode(row["src"]) + [EOS_ID]
        tgt_ids = [BOS_ID] + self.tgt_vocab.encode(row["tgt"]) + [EOS_ID]
        return {
            "id": row["id"],
            "src_ids": torch.tensor(src_ids, dtype=torch.long),
            "tgt_ids": torch.tensor(tgt_ids, dtype=torch.long),
            "src_tokens": row["src"],
            "src_text": row["src_text"],
            "ref_text": row["ref_text"],
        }


class CollateBatch:

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        src_tensors = [item["src_ids"] for item in batch]
        tgt_tensors = [item["tgt_ids"] for item in batch]

        src_lengths = torch.tensor([len(seq) for seq in src_tensors], dtype=torch.long)
        src_padded = pad_sequence(src_tensors, batch_first=True, padding_value=PAD_ID)
        tgt_padded = pad_sequence(tgt_tensors, batch_first=True, padding_value=PAD_ID)

        return {
            "ids": [item["id"] for item in batch],
            "src": src_padded,
            "src_lengths": src_lengths,
            "tgt": tgt_padded,
            "src_tokens": [item["src_tokens"] for item in batch],
            "src_texts": [item["src_text"] for item in batch],
            "ref_texts": [item["ref_text"] for item in batch],
        }


def build_dataloaders(
    data_root: Path | str,
    max_words: int,
    vocab_limit: int,
    min_freq: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    root = Path(data_root)
    train_rows = load_phomt_split(root / "small-train.json", max_words=max_words)
    dev_rows = load_phomt_split(root / "small-dev.json", max_words=max_words)
    test_rows = load_phomt_split(root / "small-test.json", max_words=max_words)

    if not train_rows:
        raise ValueError(f"No valid training pairs loaded from {root / 'small-train.json'}")

    src_vocab = Vocabulary.build((r["src"] for r in train_rows), vocab_limit=vocab_limit, min_freq=min_freq)
    tgt_vocab = Vocabulary.build((r["tgt"] for r in train_rows), vocab_limit=vocab_limit, min_freq=min_freq)

    train_dataset = TranslationDataset(train_rows, src_vocab, tgt_vocab)
    dev_dataset = TranslationDataset(dev_rows, src_vocab, tgt_vocab)
    test_dataset = TranslationDataset(test_rows, src_vocab, tgt_vocab)

    collate_fn = CollateBatch()
    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        generator=generator,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    return {
        "train_loader": train_loader,
        "dev_loader": dev_loader,
        "test_loader": test_loader,
        "train_rows": train_rows,
        "dev_rows": dev_rows,
        "test_rows": test_rows,
        "src_vocab": src_vocab,
        "tgt_vocab": tgt_vocab,
    }
