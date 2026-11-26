from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def default_output_root() -> Path:
    kaggle_working = Path("/kaggle/working")
    root = kaggle_working / "outputs" if kaggle_working.exists() else Path.cwd() / "outputs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def prepare_run_dir(output_root: Path | str, exp_name: str) -> Path:
    run_dir = Path(output_root) / exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_json(data: Any, path: Path | str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)
    return target


def load_json(path: Path | str) -> Any:
    target = Path(path)
    with target.open("r", encoding="utf-8-sig") as fp:
        return json.load(fp)


def save_checkpoint(state: dict[str, Any], path: Path | str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, target)
    return target


def load_checkpoint(path: Path | str, map_location: Any = None) -> dict[str, Any]:
    target = Path(path)
    return torch.load(target, map_location=map_location, weights_only=False)
