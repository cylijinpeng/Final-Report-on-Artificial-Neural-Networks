"""Train a simple DNN-based intent classifier with four hidden layers."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import torch
from torch import nn
from torch.utils.data import DataLoader

from dnn_common import (
    IntentDataset,
    build_label_map,
    build_vocab,
    classification_metrics,
    evaluate_predictions,
    label_class_by_label,
    load_dataframe,
    per_label_report,
    run_epoch,
    save_history,
    save_summary,
    set_seed,
)

# 可调参数：batch_size、embedding_dim、hidden_dim 等


BASE_DIR = Path(__file__).resolve().parent.parent


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else (BASE_DIR / path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_path", type=Path, default=Path("data/train_split.csv"))
    parser.add_argument("--val_path", type=Path, default=Path("data/val_split.csv"))
    parser.add_argument("--test_path", type=Path, default=Path("data/test_split.csv"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embedding_dim", type=int, default=1024)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--hidden_dim2", type=int, default=128)
    parser.add_argument("--hidden_dim3", type=int, default=64)
    parser.add_argument("--hidden_dim4", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--max_vocab_size", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model_out", type=Path, default=Path("intent_dnn_hide4.pt"))
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (0 disables early stopping).")
    parser.add_argument("--metrics_out", type=Path, default=None, help="CSV file to store per-epoch metrics.")
    parser.add_argument("--summary_out", type=Path, default=None, help="JSON file to store final test metrics.")
    return parser.parse_args()


class IntentDNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        hidden_dim2: int,
        hidden_dim3: int,
        hidden_dim4: int,
        num_classes: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim2)
        self.fc3 = nn.Linear(hidden_dim2, hidden_dim3)
        self.fc4 = nn.Linear(hidden_dim3, hidden_dim4)
        self.fc5 = nn.Linear(hidden_dim4, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(inputs)
        mask = (inputs != 0).unsqueeze(-1)
        summed = (embedded * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1)
        averaged = summed / lengths
        x = self.dropout(averaged)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        x = torch.relu(self.fc3(x))
        x = self.dropout(x)
        x = torch.relu(self.fc4(x))
        x = self.dropout(x)
        return self.fc5(x)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    train_df = load_dataframe(resolve_path(args.train_path))
    val_df = load_dataframe(resolve_path(args.val_path))
    test_df = load_dataframe(resolve_path(args.test_path))

    label_class_map = label_class_by_label(train_df)
    label_to_index, index_to_label = build_label_map(train_df["label"].tolist())
    num_classes = len(label_to_index)

    vocab = build_vocab(train_df["text"].tolist(), args.max_vocab_size)

    train_dataset = IntentDataset(train_df, vocab, label_to_index, args.max_length)
    val_dataset = IntentDataset(val_df, vocab, label_to_index, args.max_length)
    test_dataset = IntentDataset(test_df, vocab, label_to_index, args.max_length)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

    device = torch.device(args.device)
    model = IntentDNN(
        vocab_size=len(vocab),
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        hidden_dim2=args.hidden_dim2,
        hidden_dim3=args.hidden_dim3,
        hidden_dim4=args.hidden_dim4,
        num_classes=num_classes,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_accuracy = 0.0
    epochs_without_improvement = 0
    best_epoch = 0
    history: List[Dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, optimizer, criterion, device, train=False)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )
        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            best_epoch = epoch
            args_to_save = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "vocab": vocab,
                    "label_to_index": label_to_index,
                    "index_to_label": index_to_label,
                    "args": args_to_save,
                },
                args.model_out,
            )
            print(f"Saved new best model to {args.model_out} (val_accuracy={val_acc:.4f})")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(f"Early stopping triggered after {epoch} epochs (best epoch: {best_epoch}).")
            break

    if args.metrics_out is not None:
        save_history(history, args.metrics_out)

    if args.model_out.exists():
        checkpoint = torch.load(args.model_out, map_location=device)
        model.load_state_dict(checkpoint["model_state"])

    test_loss, test_acc, predictions, labels = evaluate_predictions(model, test_loader, criterion, device)
    metrics = classification_metrics(predictions, labels, num_classes)
    print(f"Best validation accuracy: {best_accuracy:.4f} (epoch {best_epoch})")
    print(f"Final test loss: {test_loss:.4f} | test accuracy: {metrics['accuracy']:.4f}")
    print(f"Test macro recall: {metrics['macro_recall']:.4f} | macro f1: {metrics['macro_f1']:.4f}")

    if args.summary_out is not None:
        summary = {
            "best_val_accuracy": best_accuracy,
            "best_epoch": best_epoch,
            "test_loss": test_loss,
            "test_accuracy": metrics["accuracy"],
            "test_macro_precision": metrics["macro_precision"],
            "test_macro_recall": metrics["macro_recall"],
            "test_macro_f1": metrics["macro_f1"],
            "per_label": per_label_report(predictions, labels, index_to_label, label_class_map),
        }
        save_summary(summary, args.summary_out)


if __name__ == "__main__":
    main()
