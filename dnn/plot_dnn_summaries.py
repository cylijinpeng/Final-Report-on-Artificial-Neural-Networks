"""Plot DNN summary.json results (overall + per-label heatmap)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


BASE_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs_dir", type=Path, default=BASE_DIR / "loss_runs", help="Directory containing *_summary.json.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Deprecated. Base output path; writes <stem>_overall.png and <stem>_heatmap.png.",
    )
    parser.add_argument("--out_overall", type=Path, default=BASE_DIR / "summary_overall.png", help="Overall bar chart output.")
    parser.add_argument("--out_heatmap", type=Path, default=BASE_DIR / "summary_heatmap.png", help="Per-label heatmap output.")
    parser.add_argument(
        "--metric",
        type=str,
        default="f1",
        choices=("f1", "precision", "recall", "accuracy"),
        help="Per-label metric to visualize as a heatmap.",
    )
    parser.add_argument("--annotate", action="store_true", help="Annotate heatmap cells with values.")
    parser.add_argument("--glob", type=str, default="*_summary.json", help="Glob pattern to pick summary files.")
    return parser.parse_args()


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def pretty_model_name(summary_path: Path) -> str:
    name = summary_path.stem
    if name.endswith("_summary"):
        name = name[: -len("_summary")]
    if name.startswith("train_"):
        name = name[len("train_") :]
    if name.startswith("dnn_"):
        name = name[len("dnn_") :]
    return name


def collect_summaries(paths: Sequence[Path]) -> List[Tuple[str, Dict]]:
    rows: List[Tuple[str, Dict]] = []
    for path in sorted(paths, key=lambda p: p.name):
        summary = load_json(path)
        rows.append((pretty_model_name(path), summary))
    return rows


def label_names(label_ids: Sequence[int], summaries: Sequence[Dict]) -> List[str]:
    label_to_class: Dict[int, str] = {}
    for summary in summaries:
        per_label = summary.get("per_label") or {}
        if not isinstance(per_label, dict):
            continue
        for label_str, entry in per_label.items():
            try:
                label_id = int(label_str)
            except ValueError:
                continue
            label_class = entry.get("label_class")
            if label_class and label_id not in label_to_class:
                label_to_class[label_id] = str(label_class)
    names: List[str] = []
    for label_id in label_ids:
        label_class = label_to_class.get(label_id)
        names.append(f"{label_id} {label_class}" if label_class else str(label_id))
    return names


def per_label_matrix(
    label_ids: Sequence[int], summaries: Sequence[Dict], metric_key: str
) -> List[List[Optional[float]]]:
    matrix: List[List[Optional[float]]] = []
    for label_id in label_ids:
        row: List[Optional[float]] = []
        for summary in summaries:
            per_label = summary.get("per_label") or {}
            entry = per_label.get(str(label_id)) if isinstance(per_label, dict) else None
            value = None
            if isinstance(entry, dict) and metric_key in entry:
                try:
                    value = float(entry[metric_key])
                except (TypeError, ValueError):
                    value = None
            row.append(value)
        matrix.append(row)
    return matrix


def apply_cjk_font(plt) -> None:
    from matplotlib import font_manager

    candidate_fonts = [
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
    ]
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font_name in candidate_fonts:
        if font_name in available_fonts:
            plt.rcParams["font.sans-serif"] = [font_name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def resolve_outputs(args: argparse.Namespace) -> Tuple[Path, Path]:
    if args.out is None:
        return args.out_overall, args.out_heatmap
    overall_out = args.out.with_name(f"{args.out.stem}_overall{args.out.suffix}")
    heatmap_out = args.out.with_name(f"{args.out.stem}_heatmap{args.out.suffix}")
    return overall_out, heatmap_out


def plot_overall_bars(model_names: Sequence[str], summaries: Sequence[Dict], output_path: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    keys_and_labels = [
        ("test_accuracy", "test_accuracy"),
        ("test_macro_precision", "test_macro_precision"),
        ("test_macro_recall", "test_macro_recall"),
        ("test_macro_f1", "test_macro_f1"),
    ]
    values_by_metric = [
        [float(summary.get(key, 0.0)) for summary in summaries] for key, _ in keys_and_labels
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(model_names))
    num_metrics = len(keys_and_labels)
    width = 0.18
    offsets = (np.arange(num_metrics) - (num_metrics - 1) / 2) * width

    for idx, ((_, label), vals) in enumerate(zip(keys_and_labels, values_by_metric, strict=True)):
        ax.bar(x + offsets[idx], vals, width, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Overall Test Metrics")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncols=2)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved overall bar chart to {output_path}")


def plot_per_label_heatmap(
    model_names: Sequence[str],
    summaries: Sequence[Dict],
    label_ids: Sequence[int],
    metric: str,
    output_path: Path,
    annotate: bool,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    matrix = per_label_matrix(label_ids, summaries, metric)
    mat = np.array([[np.nan if v is None else v for v in row] for row in matrix], dtype=float)

    fig, ax = plt.subplots(figsize=(12, 9))
    im = ax.imshow(mat, aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
    ax.set_xticks(np.arange(len(model_names)))
    ax.set_xticklabels(model_names)
    ax.set_yticks(np.arange(len(label_ids)))
    ax.set_yticklabels(label_names(label_ids, summaries))
    ax.set_title(f"Per-label {metric} (Test)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    if annotate:
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if np.isnan(val):
                    continue
                color = "white" if val < 0.5 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=color)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved per-label heatmap to {output_path}")


def main() -> None:
    args = parse_args()
    summary_paths = list(args.runs_dir.glob(args.glob))
    if not summary_paths:
        raise SystemExit(f"No summary files found in {args.runs_dir} with pattern {args.glob!r}")

    collected = collect_summaries(summary_paths)
    model_names = [name for name, _ in collected]
    summaries = [summary for _, summary in collected]

    label_set = set()
    for summary in summaries:
        per_label = summary.get("per_label") or {}
        if isinstance(per_label, dict):
            for label_str in per_label.keys():
                try:
                    label_set.add(int(label_str))
                except ValueError:
                    continue
    label_ids = sorted(label_set)

    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        raise SystemExit("Missing matplotlib/numpy. Install with: python -m pip install matplotlib numpy") from exc

    apply_cjk_font(plt)

    out_overall, out_heatmap = resolve_outputs(args)
    plot_overall_bars(model_names, summaries, out_overall)
    plot_per_label_heatmap(model_names, summaries, label_ids, args.metric, out_heatmap, args.annotate)


if __name__ == "__main__":
    main()
