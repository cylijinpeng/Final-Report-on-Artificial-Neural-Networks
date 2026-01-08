"""Shared utilities for DNN intent training scripts."""

from __future__ import annotations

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
from torch.utils.data import DataLoader, Dataset


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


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
