"""Train an LSTM-based intent classifier on the dataset."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BASE_DIR = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_path", type=Path, default=Path("data/train_split.csv"))
    parser.add_argument("--val_path", type=Path, default=Path("data/val_split.csv"))
    parser.add_argument("--test_path", type=Path, default=Path("data/test_split.csv"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--max_vocab_size", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model_out", type=Path, default=Path("intent_lstm.pt"))
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (0 disables early stopping).")
    parser.add_argument("--metrics_out", type=Path, default=None, help="CSV file to store per-epoch metrics.")
    parser.add_argument("--summary_out", type=Path, default=None, help="JSON file to store final test metrics.")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else (BASE_DIR / path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_dataframe(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    columns = ["text", "label"]
    if "label_class" in df.columns:
        columns = ["text", "label_class", "label"]
    df = df[columns].dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    return df


def build_label_map(labels: Sequence[int]) -> Tuple[Dict[int, int], Dict[int, int]]:
    unique_labels = sorted(set(labels))
    label_to_index = {label: idx for idx, label in enumerate(unique_labels)}
    index_to_label = {idx: label for label, idx in label_to_index.items()}
    return label_to_index, index_to_label


def build_vocab(texts: Iterable[str], max_vocab_size: int) -> Dict[str, int]:
    counter: Counter = Counter()
    for text in texts:
        counter.update(text)
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for char, _ in counter.most_common(max_vocab_size - len(vocab)):
        vocab[char] = len(vocab)
    return vocab


def encode_text(text: str, vocab: Dict[str, int], max_length: int) -> List[int]:
    ids = [vocab.get(char, vocab[UNK_TOKEN]) for char in text[:max_length]]
    if len(ids) < max_length:
        ids.extend([vocab[PAD_TOKEN]] * (max_length - len(ids)))
    return ids


class IntentDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        vocab: Dict[str, int],
        label_to_index: Dict[int, int],
        max_length: int,
    ) -> None:
        self.texts = dataframe["text"].tolist()
        self.labels = dataframe["label"].map(label_to_index).tolist()
        self.vocab = vocab
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        text_ids = encode_text(self.texts[idx], self.vocab, self.max_length)
        label = self.labels[idx]
        return torch.tensor(text_ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)


class IntentLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_classes: int,
        dropout: float,
        bidirectional: bool,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=bidirectional,
        )
        self.dropout = nn.Dropout(dropout)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        direction_multiplier = 2 if bidirectional else 1
        self.fc = nn.Linear(hidden_dim * direction_multiplier, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        lengths = (inputs != 0).sum(dim=1).clamp(min=1).cpu()
        embedded = self.embedding(inputs)
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        num_directions = 2 if self.bidirectional else 1
        h_n = h_n.view(self.num_layers, num_directions, inputs.size(0), self.hidden_dim)
        last_layer = h_n[-1]
        if num_directions == 2:
            features = torch.cat([last_layer[0], last_layer[1]], dim=1)
        else:
            features = last_layer[0]
        features = self.dropout(features)
        return self.fc(features)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    train: bool = True,
) -> Tuple[float, float]:
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    with torch.set_grad_enabled(train):
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            logits = model(inputs)
            loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            predictions = logits.argmax(dim=1)
            correct_predictions += (predictions == labels).sum().item()
            total_samples += labels.size(0)

    avg_loss = total_loss / total_samples
    accuracy = correct_predictions / total_samples
    return avg_loss, accuracy


def evaluate_predictions(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, List[int], List[int]]:
    model.eval()
    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    all_predictions: List[int] = []
    all_labels: List[int] = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            logits = model(inputs)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            predictions = logits.argmax(dim=1)
            correct_predictions += (predictions == labels).sum().item()
            total_samples += labels.size(0)
            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / total_samples
    accuracy = correct_predictions / total_samples
    return avg_loss, accuracy, all_predictions, all_labels


def classification_metrics(predictions: Sequence[int], labels: Sequence[int], num_classes: int) -> Dict[str, float]:
    if not labels:
        return {"accuracy": 0.0, "macro_precision": 0.0, "macro_recall": 0.0, "macro_f1": 0.0}

    tp = [0] * num_classes
    fp = [0] * num_classes
    fn = [0] * num_classes
    correct = 0

    for pred, label in zip(predictions, labels):
        if pred == label:
            correct += 1
            tp[label] += 1
        else:
            fp[pred] += 1
            fn[label] += 1

    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    for idx in range(num_classes):
        precision = tp[idx] / (tp[idx] + fp[idx]) if (tp[idx] + fp[idx]) > 0 else 0.0
        recall = tp[idx] / (tp[idx] + fn[idx]) if (tp[idx] + fn[idx]) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    accuracy = correct / len(labels)
    return {
        "accuracy": accuracy,
        "macro_precision": sum(precisions) / num_classes,
        "macro_recall": sum(recalls) / num_classes,
        "macro_f1": sum(f1s) / num_classes,
    }


def per_class_metrics(predictions: Sequence[int], labels: Sequence[int], num_classes: int) -> Dict[int, Dict[str, float | int]]:
    total_samples = len(labels)
    if total_samples == 0:
        return {}

    tp = [0] * num_classes
    fp = [0] * num_classes
    fn = [0] * num_classes

    for pred, label in zip(predictions, labels):
        if pred == label:
            tp[label] += 1
        else:
            fp[pred] += 1
            fn[label] += 1

    metrics_by_class: Dict[int, Dict[str, float | int]] = {}
    for idx in range(num_classes):
        support = tp[idx] + fn[idx]
        predicted = tp[idx] + fp[idx]
        tn = total_samples - tp[idx] - fp[idx] - fn[idx]

        precision = tp[idx] / predicted if predicted > 0 else 0.0
        recall = tp[idx] / support if support > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp[idx] + tn) / total_samples

        metrics_by_class[idx] = {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(support),
            "tp": int(tp[idx]),
            "fp": int(fp[idx]),
            "fn": int(fn[idx]),
            "tn": int(tn),
        }
    return metrics_by_class


def label_class_by_label(dataframe: pd.DataFrame) -> Dict[int, str]:
    if "label_class" not in dataframe.columns:
        return {}
    df = dataframe.dropna(subset=["label", "label_class"]).copy()
    if df.empty:
        return {}
    df["label"] = df["label"].astype(int)
    return df.groupby("label")["label_class"].agg(lambda x: x.iloc[0]).to_dict()


def per_label_report(
    predictions: Sequence[int],
    labels: Sequence[int],
    index_to_label: Dict[int, int],
    label_class_map: Dict[int, str] | None = None,
) -> Dict[str, Dict[str, float | int | str]]:
    num_classes = len(index_to_label)
    metrics_by_class = per_class_metrics(predictions, labels, num_classes)
    report: Dict[str, Dict[str, float | int | str]] = {}
    for class_index in range(num_classes):
        label_value = index_to_label[class_index]
        entry = dict(metrics_by_class.get(class_index, {}))
        entry["label"] = int(label_value)
        entry["label_index"] = int(class_index)
        if label_class_map and label_value in label_class_map:
            entry["label_class"] = label_class_map[label_value]
        report[str(label_value)] = entry
    return report


def save_history(history: List[Dict[str, float]], path: Path) -> None:
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(row)


def save_summary(summary: Dict[str, float], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)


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
    model = IntentLSTM(
        vocab_size=len(vocab),
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_classes=num_classes,
        dropout=args.dropout,
        bidirectional=args.bidirectional,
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
