"""Run multiple DNN trainers and plot train/val loss + accuracy curves."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


BASE_DIR = Path(__file__).resolve().parent

# python compare_loss_curves.py --skip_train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scripts",
        nargs="*",
        default=[
            "train_dnn_hide1.py",
            "train_dnn_hide2.py",
            "train_dnn_hide3.py",
            "train_dnn_hide4.py",
        ],
        help="Training scripts to run in order.",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=0, help="Set 0 to disable early stopping.")
    parser.add_argument("--runs_dir", type=Path, default=BASE_DIR / "loss_runs")
    parser.add_argument("--out", type=Path, default=BASE_DIR / "loss_compare.png")
    parser.add_argument("--summary_out", type=Path, default=None, help="Aggregate summary CSV output path.")
    parser.add_argument("--show", action="store_true", help="Show the plot interactively.")
    parser.add_argument("--skip_train", action="store_true", help="Skip training and only plot saved metrics.")
    parser.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help="Extra args passed to each trainer, e.g. -- --batch_size 128",
    )
    return parser.parse_args()


def resolve_script(path: Path) -> Path:
    return path if path.is_absolute() else (BASE_DIR / path)


def run_training(
    script: Path,
    epochs: int,
    patience: int,
    metrics_out: Path,
    summary_out: Path,
    extra_args: Sequence[str],
) -> None:
    cmd = [
        sys.executable,
        str(script),
        "--epochs",
        str(epochs),
        "--patience",
        str(patience),
        "--metrics_out",
        str(metrics_out),
        "--summary_out",
        str(summary_out),
    ] + list(extra_args)
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    if process.stdout is None:
        raise RuntimeError("Failed to capture training output.")

    for line in process.stdout:
        print(f"[{script.name}] {line}", end="")

    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"{script} exited with code {return_code}")


def read_history(path: Path) -> Dict[str, List[float]]:
    train_losses: List[float] = []
    train_accs: List[float] = []
    val_losses: List[float] = []
    val_accs: List[float] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            train_losses.append(float(row["train_loss"]))
            train_accs.append(float(row["train_acc"]))
            val_losses.append(float(row["val_loss"]))
            val_accs.append(float(row["val_acc"]))
    if not train_losses or not val_losses:
        raise RuntimeError(f"No loss values found in {path}")
    return {
        "train_loss": train_losses,
        "train_acc": train_accs,
        "val_loss": val_losses,
        "val_acc": val_accs,
    }


def read_summary(path: Path) -> Dict[str, float]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_summary(rows: List[Dict[str, float]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "script",
        "best_val_accuracy",
        "best_epoch",
        "test_loss",
        "test_accuracy",
        "test_macro_precision",
        "test_macro_recall",
        "test_macro_f1",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_metrics(results: Dict[str, Dict[str, List[float]]], output_path: Path, show: bool) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Missing matplotlib. Install with: python -m pip install matplotlib") from exc

    plt.figure(figsize=(12, 10))
    ax_train_loss = plt.subplot(2, 2, 1)
    ax_train_loss.set_title("Training Loss")
    ax_train_loss.set_xlabel("Epoch")
    ax_train_loss.set_ylabel("Loss")

    ax_train_acc = plt.subplot(2, 2, 2)
    ax_train_acc.set_title("Training Accuracy")
    ax_train_acc.set_xlabel("Epoch")
    ax_train_acc.set_ylabel("Accuracy")

    ax_val_loss = plt.subplot(2, 2, 3)
    ax_val_loss.set_title("Validation Loss")
    ax_val_loss.set_xlabel("Epoch")
    ax_val_loss.set_ylabel("Loss")

    ax_val_acc = plt.subplot(2, 2, 4)
    ax_val_acc.set_title("Validation Accuracy")
    ax_val_acc.set_xlabel("Epoch")
    ax_val_acc.set_ylabel("Accuracy")

    for name, metrics in results.items():
        epochs = list(range(1, len(metrics["train_loss"]) + 1))
        ax_train_loss.plot(epochs, metrics["train_loss"], label=name)
        ax_train_acc.plot(epochs, metrics["train_acc"], label=name)
        ax_val_loss.plot(epochs, metrics["val_loss"], label=name)
        ax_val_acc.plot(epochs, metrics["val_acc"], label=name)

    ax_train_loss.legend()
    ax_train_acc.legend()
    ax_val_loss.legend()
    ax_val_acc.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved loss plot to {output_path}")
    if show:
        plt.show()


def main() -> None:
    args = parse_args()
    scripts = [resolve_script(Path(script)) for script in args.scripts]
    for script in scripts:
        if not script.exists():
            raise SystemExit(f"Missing script: {script}")

    results: Dict[str, Dict[str, List[float]]] = {}
    summary_rows: List[Dict[str, float]] = []
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    summary_out = args.summary_out or (args.runs_dir / "summary.csv")
    for script in scripts:
        metrics_path = args.runs_dir / f"{script.stem}_metrics.csv"
        summary_path = args.runs_dir / f"{script.stem}_summary.json"
        if not args.skip_train:
            run_training(script, args.epochs, args.patience, metrics_path, summary_path, args.extra_args)
        if not metrics_path.exists():
            raise RuntimeError(f"Missing metrics file: {metrics_path}")
        results[script.stem] = read_history(metrics_path)
        if summary_path.exists():
            summary = read_summary(summary_path)
            summary_rows.append({"script": script.stem, **summary})

    plot_metrics(results, args.out, args.show)
    if summary_rows:
        write_summary(summary_rows, summary_out)
        print(f"Saved summary metrics to {summary_out}")


if __name__ == "__main__":
    main()
