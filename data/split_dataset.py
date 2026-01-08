"""Utility to merge the provided CSV files and create new train/val/test splits."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else (BASE_DIR / path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_path", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--test_path", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--train_ratio", type=float, default=0.8, help="Fraction of data assigned to training.")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Fraction of data assigned to validation.")
    parser.add_argument("--test_ratio", type=float, default=0.1, help="Fraction of data assigned to held-out testing.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=Path, default=Path("data"))
    parser.add_argument("--train_out", type=str, default="train_split.csv")
    parser.add_argument("--val_out", type=str, default="val_split.csv")
    parser.add_argument("--test_out", type=str, default="test_split.csv")
    return parser.parse_args()


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"Ratios must sum to 1.0, got {total}")


def load_data(paths: Sequence[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in paths]
    df = pd.concat(frames, ignore_index=True)
    if "label" not in df.columns or "text" not in df.columns:
        raise ValueError("Expected columns 'text' and 'label' in the input CSVs.")
    df = df[["text", "label_class", "label"]].dropna()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    return df


def stratified_split(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_indices: List[int] = []
    val_indices: List[int] = []
    test_indices: List[int] = []

    for label, group in df.groupby("label"):
        idx = group.index.to_numpy()
        rng.shuffle(idx)
        n = len(idx)
        n_test = int(np.floor(n * test_ratio))
        n_val = int(np.floor(n * val_ratio))
        n_train = n - n_test - n_val
        if n_train <= 0:
            raise ValueError(f"Not enough samples for label {label} to satisfy the requested ratios.")
        test_indices.extend(idx[:n_test])
        val_indices.extend(idx[n_test : n_test + n_val])
        train_indices.extend(idx[n_test + n_val :])

    train_df = df.loc[train_indices].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_df = df.loc[val_indices].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    test_df = df.loc[test_indices].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    return train_df, val_df, test_df


def save_split(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)
    df = load_data([resolve_path(args.train_path), resolve_path(args.test_path)])
    train_df, val_df, test_df = stratified_split(df, args.train_ratio, args.val_ratio, args.test_ratio, args.seed)

    output_dir = resolve_path(args.output_dir)
    train_path = output_dir / args.train_out
    val_path = output_dir / args.val_out
    test_path = output_dir / args.test_out

    save_split(train_df, train_path)
    save_split(val_df, val_path)
    save_split(test_df, test_path)

    print(f"Created {train_path} ({len(train_df)} rows)")
    print(f"Created {val_path} ({len(val_df)} rows)")
    print(f"Created {test_path} ({len(test_df)} rows)")


if __name__ == "__main__":
    main()
