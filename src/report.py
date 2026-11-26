"""Trực quan hóa biểu đồ và bảng tổng hợp so sánh kết quả cho notebook."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.artifacts import default_output_root


def _is_interactive_backend() -> bool:
    backend = plt.get_backend().lower()
    return "agg" not in backend and "pdf" not in backend and "ps" not in backend


def _finalize_figure(fig: plt.Figure, save_path: Path | None = None) -> None:
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if _is_interactive_backend():
        plt.show()
    plt.close(fig)


def show_result(result: dict[str, Any]) -> None:
    run_dir = Path(result["run_dir"])
    dev_rouge = float(result["dev_metrics"]["rougeL_f1"])
    test_rouge = float(result["test_metrics"]["rougeL_f1"])

    print("=" * 72)
    print(f"Mô hình         : {result['display_name']} ({result['attention_mode']})")
    print(f"Best epoch      : {result['best_epoch']}")
    print(f"ROUGE-L (dev)   : {dev_rouge:.4f}")
    print(f"ROUGE-L (test)  : {test_rouge:.4f}")
    print(f"Số tham số      : {result['num_params']:,}")
    print(f"Giây / epoch    : {result['avg_sec_per_epoch']:.2f}s")
    print("=" * 72)

    history = result.get("history", [])
    if history:
        epochs = [row["epoch"] for row in history]
        train_losses = [row["train_loss"] for row in history]
        dev_rouges = [row["dev_rougeL_f1"] for row in history]

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        axes[0].plot(epochs, train_losses, marker="o", linewidth=2, color="#1f77b4")
        axes[0].set_title(f"{result['display_name']} — Train Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Cross-Entropy Loss")
        axes[0].grid(True, linestyle="--", alpha=0.4)

        axes[1].plot(epochs, dev_rouges, marker="s", linewidth=2, color="#2ca02c")
        axes[1].axvline(result["best_epoch"], color="#d62728", linestyle=":", label=f"Best (ep {result['best_epoch']})")
        axes[1].set_title(f"{result['display_name']} — Dev ROUGE-L F1")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("ROUGE-L F1")
        axes[1].legend()
        axes[1].grid(True, linestyle="--", alpha=0.4)

        fig.tight_layout()
        _finalize_figure(fig, save_path=run_dir / "learning_curves.png")

    samples = result.get("samples", [])
    if samples:
        print("\nMột số câu dịch mẫu trên tập test:")
        for idx, sample in enumerate(samples, start=1):
            print(f"\n--- Mẫu {idx} [{sample.get('category', '')}] (ROUGE-L = {sample['rougeL_f1']:.4f}) ---")
            print(f"  EN (nguồn)     : {sample['src_text']}")
            print(f"  VI (tham chiếu): {sample['ref_text']}")
            print(f"  VI (mô hình)   : {sample['pred_text']}")

    plot_attention = bool(result.get("config", {}).get("plot_attention", False))
    if plot_attention and samples:
        for idx, sample in enumerate(samples, start=1):
            attn = sample.get("attention")
            if not attn:
                continue
            matrix = np.asarray(attn, dtype=float)
            src_tokens = sample.get("src_tokens", [])[: matrix.shape[1]]
            pred_tokens = sample.get("pred_tokens", [])[: matrix.shape[0]]

            fig_w = max(6.5, min(14.0, len(src_tokens) * 0.55 + 2.0))
            fig_h = max(4.5, min(12.0, len(pred_tokens) * 0.45 + 1.8))
            fig, ax = plt.subplots(figsize=(fig_w, fig_h))
            im = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0.0, vmax=max(1e-6, float(matrix.max())))
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            ax.set_xticks(range(len(src_tokens)))
            ax.set_xticklabels(src_tokens, rotation=45, ha="right", fontsize=9)
            ax.set_yticks(range(len(pred_tokens)))
            ax.set_yticklabels(pred_tokens, fontsize=9)
            ax.set_xlabel("Token nguồn (EN)")
            ax.set_ylabel("Token đích dự đoán (VI)")
            ax.set_title(
                f"{result['display_name']} — Attention Heatmap #{idx} (ROUGE-L={sample['rougeL_f1']:.4f})"
            )
            fig.tight_layout()
            _finalize_figure(fig, save_path=run_dir / f"attention_{idx}.png")


def show_pair(res_a: dict[str, Any], res_b: dict[str, Any]) -> None:
    hist_a = res_a.get("history", [])
    hist_b = res_b.get("history", [])

    if hist_a and hist_b:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))

        axes[0].plot(
            [r["epoch"] for r in hist_a],
            [r["train_loss"] for r in hist_a],
            marker="o",
            linewidth=2,
            label=res_a["display_name"],
        )
        axes[0].plot(
            [r["epoch"] for r in hist_b],
            [r["train_loss"] for r in hist_b],
            marker="s",
            linewidth=2,
            label=res_b["display_name"],
        )
        axes[0].set_title("So sánh Train Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Cross-Entropy Loss")
        axes[0].legend()
        axes[0].grid(True, linestyle="--", alpha=0.4)

        axes[1].plot(
            [r["epoch"] for r in hist_a],
            [r["dev_rougeL_f1"] for r in hist_a],
            marker="o",
            linewidth=2,
            label=res_a["display_name"],
        )
        axes[1].plot(
            [r["epoch"] for r in hist_b],
            [r["dev_rougeL_f1"] for r in hist_b],
            marker="s",
            linewidth=2,
            label=res_b["display_name"],
        )
        axes[1].set_title("So sánh Dev ROUGE-L F1")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("ROUGE-L F1")
        axes[1].legend()
        axes[1].grid(True, linestyle="--", alpha=0.4)

        fig.tight_layout()
        out_root = Path(res_a.get("output_root", default_output_root()))
        save_path = out_root / f"compare_{res_a['name']}_vs_{res_b['name']}.png"
        _finalize_figure(fig, save_path=save_path)

    pair_df = pd.DataFrame(
        [
            {
                "Mô hình": res["display_name"],
                "Best epoch": res["best_epoch"],
                "ROUGE-L dev": round(float(res["dev_metrics"]["rougeL_f1"]), 4),
                "ROUGE-L test": round(float(res["test_metrics"]["rougeL_f1"]), 4),
                "Số tham số": int(res["num_params"]),
                "Giây/epoch": round(float(res["avg_sec_per_epoch"]), 2),
            }
            for res in (res_a, res_b)
        ]
    )
    print("\nĐối chiếu trực tiếp 2 mô hình:")
    print(pair_df.to_string(index=False))


def results_frame(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    output_root: Path | None = None

    for res in results.values():
        if output_root is None and "output_root" in res:
            output_root = Path(res["output_root"])
        rows.append(
            {
                "Mô hình": res["display_name"],
                "ROUGE-L dev": round(float(res["dev_metrics"]["rougeL_f1"]), 4),
                "ROUGE-L test": round(float(res["test_metrics"]["rougeL_f1"]), 4),
                "Số tham số": int(res["num_params"]),
                "Giây/epoch": round(float(res["avg_sec_per_epoch"]), 2),
            }
        )

    df = pd.DataFrame(
        rows,
        columns=["Mô hình", "ROUGE-L dev", "ROUGE-L test", "Số tham số", "Giây/epoch"],
    )

    target_root = output_root if output_root is not None else default_output_root()
    target_root.mkdir(parents=True, exist_ok=True)
    df.to_csv(target_root / "comparison_summary.csv", index=False, encoding="utf-8-sig")
    return df
