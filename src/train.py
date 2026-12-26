"""
Baseline evaluation, DistilBERT fine-tuning, temperature calibration,
error analysis, and latency/throughput benchmarking for IntentFit (PS-02).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from src.calibration import (
    compute_confident_error_rate,
    compute_ece,
    compute_nll,
    fit_temperature_np,
    route_prediction,
    selective_accuracy_table,
    softmax_np,
)
from src.data_prep import (
    SPLITS_DIR,
    augment_training_records,
    load_label_map,
    load_split,
    prepare_splits,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models", "intentfit-distilbert")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
BASE_MODEL_NAME = "distilbert/distilbert-base-uncased"


class IntentDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer: Any, max_len: int = 64):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


@torch.no_grad()
def predict_logits(model: Any, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        all_logits.append(outputs.logits.cpu().numpy())
        all_labels.append(batch["labels"].numpy())
    return np.vstack(all_logits), np.concatenate(all_labels)


def evaluate_tfidf_baseline(
    train_rows: List[Dict[str, Any]], test_rows: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Fast classical baseline (TF-IDF + Logistic Regression) for comparison."""
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True)
    x_tr = vec.fit_transform([r["text"] for r in train_rows])
    y_tr = np.array([r["label"] for r in train_rows])
    x_te = vec.transform([r["text"] for r in test_rows])
    y_te = np.array([r["label"] for r in test_rows])

    clf = LogisticRegression(max_iter=400, C=4.0)
    clf.fit(x_tr, y_tr)
    probs = clf.predict_proba(x_te)
    preds = np.argmax(probs, axis=1)
    conf_err = compute_confident_error_rate(probs, y_te, threshold=0.80)
    return {
        "name": "TF-IDF + Logistic Regression",
        "accuracy": round(float(accuracy_score(y_te, preds)), 4),
        "macro_f1": round(float(f1_score(y_te, preds, average="macro")), 4),
        "nll": round(compute_nll(probs, y_te), 4),
        "ece": round(compute_ece(probs, y_te), 4),
        "confident_error_rate": conf_err["confident_error_rate_overall"],
    }


def summarize_metrics(
    name: str, logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0
) -> Dict[str, Any]:
    probs = softmax_np(logits, temperature=temperature)
    preds = np.argmax(probs, axis=1)
    conf_err = compute_confident_error_rate(probs, labels, threshold=0.80)
    return {
        "name": name,
        "temperature": temperature,
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
        "nll": round(compute_nll(probs, labels), 4),
        "ece": round(compute_ece(probs, labels), 4),
        "confident_error_rate": conf_err["confident_error_rate_overall"],
        "wrong_confident_count": conf_err["wrong_confident_count"],
        "high_conf_count": conf_err["high_conf_count"],
    }


def top_confused_pairs(
    probs: np.ndarray, labels: np.ndarray, id2label: Dict[int, str], top_k: int = 10
) -> List[Dict[str, Any]]:
    preds = np.argmax(probs, axis=1)
    pair_counts: Counter = Counter()
    for y_true, y_pred in zip(labels, preds):
        if y_true != y_pred:
            pair_counts[(int(y_true), int(y_pred))] += 1
    out: List[Dict[str, Any]] = []
    for (t_idx, p_idx), cnt in pair_counts.most_common(top_k):
        out.append(
            {
                "true_intent": id2label[t_idx],
                "predicted_intent": id2label[p_idx],
                "count": int(cnt),
            }
        )
    return out


def benchmark_throughput(model: Any, tokenizer: Any, device: torch.device) -> Dict[str, Any]:
    sample_texts = [
        "my card still hasnt arrived after 2 weeks",
        "i was charged twice for the same coffee shop transaction",
        "how do i change my app passcode",
        "atm ate my card and didnt give me cash",
    ]
    model.eval()
    results: Dict[str, Any] = {}
    for bs in (1, 16, 32):
        batch_texts = (sample_texts * ((bs // len(sample_texts)) + 1))[:bs]
        enc = tokenizer(batch_texts, truncation=True, padding=True, max_length=64, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        # Warmup
        with torch.no_grad():
            _ = model(**enc)
        iters = 8 if bs == 1 else 4
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(iters):
                _ = model(**enc)
        elapsed = time.perf_counter() - t0
        ms_per_batch = (elapsed / iters) * 1000.0
        reqs_per_sec = (bs * iters) / max(elapsed, 1e-6)
        results[f"batch_{bs}"] = {
            "ms_per_batch": round(ms_per_batch, 2),
            "ms_per_request": round(ms_per_batch / bs, 2),
            "requests_per_sec": round(reqs_per_sec, 1),
        }
    return results


def train_and_evaluate(epochs: int = 3, batch_size: int = 32, lr: float = 3e-5, max_len: int = 64) -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    if not os.path.exists(os.path.join(SPLITS_DIR, "train.jsonl")):
        prepare_splits()

    id2label, label2id = load_label_map()
    train_raw = load_split("train")
    val_rows = load_split("val")
    test_rows = load_split("test")

    train_rows = augment_training_records(train_raw, fraction=0.15, seed=42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[IntentFit] Device: {device} | Train rows (aug): {len(train_rows)} | Val: {len(val_rows)} | Test: {len(test_rows)}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    train_ds = IntentDataset([r["text"] for r in train_rows], [r["label"] for r in train_rows], tokenizer, max_len=max_len)
    val_ds = IntentDataset([r["text"] for r in val_rows], [r["label"] for r in val_rows], tokenizer, max_len=max_len)
    test_ds = IntentDataset([r["text"] for r in test_rows], [r["label"] for r in test_rows], tokenizer, max_len=max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    # 1. Baseline comparison
    tfidf_metrics = evaluate_tfidf_baseline(train_raw, test_rows)
    print(f"[Baseline TF-IDF] Test Acc: {tfidf_metrics['accuracy']:.4f} | Macro-F1: {tfidf_metrics['macro_f1']:.4f}")

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_NAME,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    # Unfine-tuned DistilBERT baseline on test
    base_logits, test_labels = predict_logits(model, test_loader, device)
    distilbert_baseline_metrics = summarize_metrics("Pretrained DistilBERT (Untuned Head)", base_logits, test_labels, temperature=1.0)
    print(f"[Baseline Untuned DistilBERT] Test Acc: {distilbert_baseline_metrics['accuracy']:.4f}")

    # 2. Fine-tuning with label smoothing + AdamW + cosine schedule
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_f1 = -1.0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            if step % 50 == 0 or step == len(train_loader):
                print(f"  Epoch {epoch}/{epochs} | Step {step}/{len(train_loader)} | Loss: {running_loss / step:.4f}")

        val_logits, val_labels = predict_logits(model, val_loader, device)
        val_probs = softmax_np(val_logits, temperature=1.0)
        val_preds = np.argmax(val_probs, axis=1)
        val_acc = float(accuracy_score(val_labels, val_preds))
        val_f1 = float(f1_score(val_labels, val_preds, average="macro"))
        epoch_sec = round(time.perf_counter() - t0, 1)
        print(f"[Epoch {epoch}] Val Acc: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f} | Time: {epoch_sec}s")
        history.append({"epoch": epoch, "train_loss": round(running_loss / len(train_loader), 4), "val_accuracy": round(val_acc, 4), "val_macro_f1": round(val_f1, 4), "seconds": epoch_sec})

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)

    # 3. Load best checkpoint and calibrate Temperature strictly on validation split
    best_model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    val_logits, val_labels = predict_logits(best_model, val_loader, device)
    best_temp = fit_temperature_np(val_logits, val_labels)
    print(f"[Calibration] Optimal Validation Temperature T = {best_temp}")

    # 4. Final untouched test evaluation
    test_logits, test_labels = predict_logits(best_model, test_loader, device)
    ft_raw_metrics = summarize_metrics("Fine-Tuned DistilBERT (Uncalibrated T=1.0)", test_logits, test_labels, temperature=1.0)
    ft_cal_metrics = summarize_metrics(f"IntentFit DistilBERT (Calibrated T={best_temp})", test_logits, test_labels, temperature=best_temp)

    cal_test_probs = softmax_np(test_logits, temperature=best_temp)
    routing_counts: Counter = Counter()
    auto_correct = 0
    auto_total = 0
    for i in range(len(test_labels)):
        res = route_prediction(cal_test_probs[i], id2label)
        routing_counts[res["decision"]] += 1
        if res["decision"] == "AUTO_ROUTE":
            auto_total += 1
            if res["predicted_intent"] == id2label[int(test_labels[i])]:
                auto_correct += 1

    throughput = benchmark_throughput(best_model, tokenizer, device)

    with open(os.path.join(SPLITS_DIR, "data_profile.json"), "r", encoding="utf-8") as f:
        data_profile = json.load(f)

    report = {
        "model_backbone": BASE_MODEL_NAME,
        "temperature": best_temp,
        "training_config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "max_length": max_len,
            "label_smoothing": 0.05,
            "train_augmentation_fraction": 0.15,
            "checkpoint_selection_metric": "val_macro_f1",
        },
        "data_profile": data_profile,
        "history": history,
        "comparisons": [
            distilbert_baseline_metrics,
            tfidf_metrics,
            ft_raw_metrics,
            ft_cal_metrics,
        ],
        "routing_simulation_test": {
            "total_messages": int(len(test_labels)),
            "counts": dict(routing_counts),
            "auto_route_coverage": round(auto_total / max(len(test_labels), 1), 4),
            "auto_route_accuracy": round(auto_correct / max(auto_total, 1), 4),
        },
        "selective_accuracy": selective_accuracy_table(cal_test_probs, test_labels),
        "top_confused_pairs": top_confused_pairs(cal_test_probs, test_labels, id2label, top_k=10),
        "throughput_benchmark": throughput,
    }

    with open(os.path.join(ARTIFACTS_DIR, "evaluation_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(MODEL_DIR, "intentfit_config.json"), "w", encoding="utf-8") as f:
        json.dump({"temperature": best_temp, "auto_conf_threshold": 0.72, "escalate_conf_threshold": 0.45, "margin_threshold": 0.22, "entropy_threshold": 0.55}, f, indent=2)

    print(json.dumps(report["comparisons"], indent=2))
    print(f"[Done] Saved model to {MODEL_DIR} and report to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-len", type=int, default=64)
    args = parser.parse_args()
    train_and_evaluate(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, max_len=args.max_len)
