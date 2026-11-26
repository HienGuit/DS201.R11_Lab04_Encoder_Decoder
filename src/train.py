"""Huấn luyện, đánh giá, trích xuất câu mẫu và điều phối thí nghiệm Lab 4."""

from __future__ import annotations

from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.artifacts import (
    default_output_root,
    load_checkpoint,
    load_json,
    prepare_run_dir,
    save_checkpoint,
    save_json,
)
from src.data import EOS_ID, PAD_ID, Vocabulary, build_dataloaders
from src.metrics import evaluate_translations, score_rouge_l
from src.models import Seq2Seq


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_one_epoch(
    model: Seq2Seq,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    teacher_forcing_ratio: float,
    grad_clip: float,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    _sync_cuda(device)
    start_time = time.perf_counter()

    total_loss = 0.0
    total_tokens = 0

    for batch in loader:
        src = batch["src"].to(device)
        src_lengths = batch["src_lengths"].to(device)
        tgt = batch["tgt"].to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(src, src_lengths, tgt, teacher_forcing_ratio=teacher_forcing_ratio)
        targets = tgt[:, 1:]

        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        non_pad = int(targets.ne(PAD_ID).sum().item())
        total_loss += float(loss.item()) * non_pad
        total_tokens += non_pad

    _sync_cuda(device)
    elapsed = time.perf_counter() - start_time
    avg_loss = total_loss / max(1, total_tokens)
    return avg_loss, elapsed


@torch.no_grad()
def evaluate_model(
    model: Seq2Seq,
    loader: torch.utils.data.DataLoader,
    tgt_vocab: Vocabulary,
    max_steps: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    total_loss = 0.0
    total_tokens = 0
    preds: list[str] = []
    refs: list[str] = []

    for batch in loader:
        src = batch["src"].to(device)
        src_lengths = batch["src_lengths"].to(device)
        tgt = batch["tgt"].to(device)

        logits = model(src, src_lengths, tgt, teacher_forcing_ratio=1.0)
        targets = tgt[:, 1:]
        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

        non_pad = int(targets.ne(PAD_ID).sum().item())
        total_loss += float(loss.item()) * non_pad
        total_tokens += non_pad

        pred_ids, _ = model.greedy_decode(src, src_lengths, max_steps=max_steps)
        for seq in pred_ids.cpu().tolist():
            preds.append(tgt_vocab.decode(seq, stop_at_eos=True))
        refs.extend(batch["ref_texts"])

    avg_nll = total_loss / max(1, total_tokens)
    metrics = evaluate_translations(preds, refs)
    return {"nll_loss": avg_nll, **metrics}


def _select_diverse_indices(scored_items: list[dict[str, Any]], k: int) -> list[tuple[int, str]]:
    n = len(scored_items)
    if n == 0 or k <= 0:
        return []
    if n <= k:
        return [(i, f"Mẫu {i + 1}") for i in range(n)]

    chosen: list[tuple[int, str]] = []
    used: set[int] = set()

    # 1. Best ROUGE-L (tie-break toward moderate length)
    best_idx = max(
        range(n),
        key=lambda i: (scored_items[i]["rougeL_f1"], -abs(scored_items[i]["src_len"] - 12)),
    )
    chosen.append((best_idx, "Dịch tốt (ROUGE-L cao)"))
    used.add(best_idx)

    if len(chosen) < k:
        # 2. Medium ROUGE-L / shorter sentence
        scores = sorted(item["rougeL_f1"] for item in scored_items)
        median_score = scores[n // 2]
        remaining = [i for i in range(n) if i not in used]
        mid_idx = min(
            remaining,
            key=lambda i: (abs(scored_items[i]["rougeL_f1"] - median_score), scored_items[i]["src_len"]),
        )
        chosen.append((mid_idx, "Dịch trung bình / câu ngắn"))
        used.add(mid_idx)

    if len(chosen) < k:
        # 3. Low ROUGE-L / longer sentence
        remaining = [i for i in range(n) if i not in used]
        hard_idx = min(
            remaining,
            key=lambda i: (scored_items[i]["rougeL_f1"], -scored_items[i]["src_len"]),
        )
        chosen.append((hard_idx, "Dịch khó / câu dài"))
        used.add(hard_idx)

    # Fill any extra slots evenly if k > 3
    if len(chosen) < k:
        remaining = [i for i in range(n) if i not in used]
        for extra_idx in remaining[: k - len(chosen)]:
            chosen.append((extra_idx, f"Mẫu {len(chosen) + 1}"))
            used.add(extra_idx)

    return chosen


@torch.no_grad()
def extract_samples(
    model: Seq2Seq,
    test_rows: list[dict[str, Any]],
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    max_steps: int,
    device: torch.device,
    k: int = 3,
    include_attention: bool = False,
) -> list[dict[str, Any]]:
    if not test_rows or k <= 0:
        return []

    model.eval()
    scored_items: list[dict[str, Any]] = []
    batch_size = 32

    for start in range(0, len(test_rows), batch_size):
        chunk = test_rows[start : start + batch_size]
        encoded_src = [torch.tensor(src_vocab.encode(r["src"]) + [EOS_ID], dtype=torch.long) for r in chunk]
        src_lengths = torch.tensor([len(s) for s in encoded_src], dtype=torch.long, device=device)
        src_padded = nn.utils.rnn.pad_sequence(
            encoded_src, batch_first=True, padding_value=PAD_ID
        ).to(device)

        pred_ids, _ = model.greedy_decode(src_padded, src_lengths, max_steps=max_steps)
        pred_lists = pred_ids.cpu().tolist()

        for row, seq in zip(chunk, pred_lists):
            pred_text = tgt_vocab.decode(seq, stop_at_eos=True)
            rouge = score_rouge_l(pred_text, row["ref_text"])["rougeL_f1"]
            scored_items.append(
                {
                    "row": row,
                    "pred_ids": seq,
                    "pred_text": pred_text,
                    "rougeL_f1": rouge,
                    "src_len": len(row["src"]),
                }
            )

    selected = _select_diverse_indices(scored_items, k=k)
    samples: list[dict[str, Any]] = []

    for idx, category in selected:
        item = scored_items[idx]
        row = item["row"]
        src_tokens_with_eos = list(row["src"]) + ["<eos>"]
        pred_tokens_with_eos = tgt_vocab.decode_tokens(
            item["pred_ids"], stop_at_eos=True, include_eos=True
        )
        attn_matrix: list[list[float]] | None = None

        if include_attention and model.attention_mode != "none":
            single_src = torch.tensor(
                [src_vocab.encode(row["src"]) + [EOS_ID]], dtype=torch.long, device=device
            )
            single_len = torch.tensor([single_src.size(1)], dtype=torch.long, device=device)
            single_pred_ids, single_attn = model.greedy_decode(
                single_src, single_len, max_steps=max_steps
            )
            pred_tokens_with_eos = tgt_vocab.decode_tokens(
                single_pred_ids[0].cpu().tolist(), stop_at_eos=True, include_eos=True
            )
            if single_attn is not None and len(pred_tokens_with_eos) > 0:
                rows_to_keep = min(len(pred_tokens_with_eos), single_attn.size(1))
                cols_to_keep = min(len(src_tokens_with_eos), single_attn.size(2))
                attn_matrix = (
                    single_attn[0, :rows_to_keep, :cols_to_keep].cpu().tolist()
                )
                pred_tokens_with_eos = pred_tokens_with_eos[:rows_to_keep]
                src_tokens_with_eos = src_tokens_with_eos[:cols_to_keep]

        samples.append(
            {
                "id": row["id"],
                "category": category,
                "src_text": row["src_text"],
                "ref_text": row["ref_text"],
                "pred_text": item["pred_text"],
                "rougeL_f1": round(float(item["rougeL_f1"]), 4),
                "src_tokens": src_tokens_with_eos,
                "pred_tokens": pred_tokens_with_eos,
                "attention": attn_matrix,
            }
        )

    return samples


def run_experiment(
    config_path: Path | str,
    data_root: Path | str,
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    config = load_json(config_path)
    out_root = default_output_root() if output_root is None else Path(output_root)
    run_dir = prepare_run_dir(out_root, config["name"])

    set_seed(int(config["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_bundle = build_dataloaders(
        data_root=data_root,
        max_words=int(config["max_words"]),
        vocab_limit=int(config["vocab_limit"]),
        min_freq=int(config["min_freq"]),
        batch_size=int(config["batch_size"]),
        seed=int(config["seed"]),
    )

    src_vocab: Vocabulary = data_bundle["src_vocab"]
    tgt_vocab: Vocabulary = data_bundle["tgt_vocab"]

    model = Seq2Seq(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        emb_dim=int(config["emb_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        num_layers=int(config["num_layers"]),
        dropout=float(config["dropout"]),
        attention_mode=config["attention_mode"],
    ).to(device)

    num_params = model.count_parameters()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]))
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    epochs = int(config["epochs"])
    max_steps = int(config["max_words"]) + 5
    best_key: tuple[float, float] | None = None
    best_epoch = 1
    best_dev_metrics: dict[str, float] = {}
    ckpt_path = run_dir / "best_model.pt"

    history: list[dict[str, Any]] = []
    epoch_times: list[float] = []

    print(
        f"[{config['display_name']}] device={device} | params={num_params:,} | "
        f"train={len(data_bundle['train_rows'])} dev={len(data_bundle['dev_rows'])} "
        f"test={len(data_bundle['test_rows'])} | vocab=({len(src_vocab)}, {len(tgt_vocab)})"
    )

    for epoch in range(1, epochs + 1):
        train_loss, epoch_sec = train_one_epoch(
            model=model,
            loader=data_bundle["train_loader"],
            optimizer=optimizer,
            criterion=criterion,
            teacher_forcing_ratio=float(config["teacher_forcing_ratio"]),
            grad_clip=float(config["grad_clip"]),
            device=device,
        )
        dev_metrics = evaluate_model(
            model=model,
            loader=data_bundle["dev_loader"],
            tgt_vocab=tgt_vocab,
            max_steps=max_steps,
            device=device,
        )

        epoch_times.append(epoch_sec)
        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_nll_loss": dev_metrics["nll_loss"],
            "dev_rougeL_f1": dev_metrics["rougeL_f1"],
            "dev_rougeL_precision": dev_metrics["rougeL_precision"],
            "dev_rougeL_recall": dev_metrics["rougeL_recall"],
            "epoch_sec": epoch_sec,
        }
        history.append(epoch_record)

        candidate_key = (dev_metrics["rougeL_f1"], -dev_metrics["nll_loss"])
        improved = best_key is None or candidate_key > best_key
        if improved:
            best_key = candidate_key
            best_epoch = epoch
            best_dev_metrics = dict(dev_metrics)
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "dev_metrics": dev_metrics,
                },
                ckpt_path,
            )

        marker = " *" if improved else ""
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} | "
            f"dev_nll={dev_metrics['nll_loss']:.4f} | dev_rougeL={dev_metrics['rougeL_f1']:.4f} | "
            f"{epoch_sec:.1f}s{marker}"
        )

    # Load best checkpoint and evaluate ONCE on the test split
    best_ckpt = load_checkpoint(ckpt_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])

    test_metrics = evaluate_model(
        model=model,
        loader=data_bundle["test_loader"],
        tgt_vocab=tgt_vocab,
        max_steps=max_steps,
        device=device,
    )

    samples = extract_samples(
        model=model,
        test_rows=data_bundle["test_rows"],
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        max_steps=max_steps,
        device=device,
        k=int(config.get("num_sample_translations", 3)),
        include_attention=bool(config.get("plot_attention", False)),
    )

    avg_sec_per_epoch = float(sum(epoch_times) / max(1, len(epoch_times)))

    summary = {
        "name": config["name"],
        "display_name": config["display_name"],
        "attention_mode": config["attention_mode"],
        "device": str(device),
        "num_params": num_params,
        "best_epoch": best_epoch,
        "avg_sec_per_epoch": avg_sec_per_epoch,
        "dev_metrics": best_dev_metrics,
        "test_metrics": test_metrics,
        "vocab_sizes": {"src": len(src_vocab), "tgt": len(tgt_vocab)},
        "split_sizes": {
            "train": len(data_bundle["train_rows"]),
            "dev": len(data_bundle["dev_rows"]),
            "test": len(data_bundle["test_rows"]),
        },
        "run_dir": str(run_dir),
    }

    save_json(history, run_dir / "history.json")
    save_json(summary, run_dir / "summary.json")
    save_json(samples, run_dir / "samples.json")

    return {
        **summary,
        "output_root": str(out_root),
        "config": config,
        "history": history,
        "samples": samples,
    }
