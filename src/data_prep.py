"""
Data exploration, stratified splitting, and training-only augmentation for BANKING77.
Keeps the official test split strictly separate from training and validation.
"""
from __future__ import annotations

import json
import os
import random
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
from datasets import load_dataset
from sklearn.model_selection import StratifiedShuffleSplit

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS_DIR = os.path.join(BASE_DIR, "data", "splits")


INFORMAL_REPLACEMENTS: List[Tuple[str, str]] = [
    ("I'm ", "im "),
    ("I am ", "im "),
    ("didn't", "didnt"),
    ("don't", "dont"),
    ("can't", "cant"),
    ("won't", "wont"),
    ("please", "pls"),
    ("because", "cuz"),
    ("you ", "u "),
    ("?", ""),
]


def _make_informal_variant(text: str, rng: random.Random) -> str:
    """Create a realistic informal customer-support variant of a training message."""
    out = text
    applied = False
    for src, dst in INFORMAL_REPLACEMENTS:
        if src in out and rng.random() < 0.6:
            out = out.replace(src, dst, 1)
            applied = True
    if not applied:
        out = out.lower().rstrip(".!?")
    out = re.sub(r"\s+", " ", out).strip()
    return out


def prepare_splits(val_ratio: float = 0.15, seed: int = 42) -> Dict[str, Any]:
    """
    Download/load PolyAI/banking77, split `train` into stratified train/val,
    and persist train.jsonl, val.jsonl, test.jsonl, label_map.json, and data_profile.json.
    """
    os.makedirs(SPLITS_DIR, exist_ok=True)
    ds = load_dataset("PolyAI/banking77")

    label_names: List[str] = list(ds["train"].features["label"].names)
    id2label = {i: name for i, name in enumerate(label_names)}
    label2id = {name: i for i, name in enumerate(label_names)}

    train_texts = list(ds["train"]["text"])
    train_labels = list(ds["train"]["label"])
    test_texts = list(ds["test"]["text"])
    test_labels = list(ds["test"]["label"])

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    tr_idx, val_idx = next(splitter.split(train_texts, train_labels))

    train_records = [
        {"text": train_texts[i], "label": int(train_labels[i]), "intent": id2label[int(train_labels[i])]}
        for i in tr_idx
    ]
    val_records = [
        {"text": train_texts[i], "label": int(train_labels[i]), "intent": id2label[int(train_labels[i])]}
        for i in val_idx
    ]
    test_records = [
        {"text": text, "label": int(lbl), "intent": id2label[int(lbl)]}
        for text, lbl in zip(test_texts, test_labels)
    ]

    def _write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    _write_jsonl(os.path.join(SPLITS_DIR, "train.jsonl"), train_records)
    _write_jsonl(os.path.join(SPLITS_DIR, "val.jsonl"), val_records)
    _write_jsonl(os.path.join(SPLITS_DIR, "test.jsonl"), test_records)

    with open(os.path.join(SPLITS_DIR, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump({"id2label": id2label, "label2id": label2id}, f, indent=2)

    # Profile dataset characteristics for documentation and UI evidence
    counts = Counter(train_labels)
    word_lengths = [len(t.split()) for t in train_texts]
    profile = {
        "dataset": "PolyAI/banking77",
        "num_intents": len(label_names),
        "raw_train_size": len(train_texts),
        "train_split_size": len(train_records),
        "val_split_size": len(val_records),
        "test_split_size": len(test_records),
        "val_ratio": val_ratio,
        "seed": seed,
        "min_class_count_raw_train": min(counts.values()),
        "max_class_count_raw_train": max(counts.values()),
        "median_words": int(np.median(word_lengths)),
        "p95_words": int(np.percentile(word_lengths, 95)),
        "max_words": int(np.max(word_lengths)),
    }
    with open(os.path.join(SPLITS_DIR, "data_profile.json"), "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)

    return profile


def load_split(name: str) -> List[Dict[str, Any]]:
    path = os.path.join(SPLITS_DIR, f"{name}.jsonl")
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_label_map() -> Tuple[Dict[int, str], Dict[str, int]]:
    path = os.path.join(SPLITS_DIR, "label_map.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    id2label = {int(k): v for k, v in data["id2label"].items()}
    return id2label, data["label2id"]


def augment_training_records(
    records: List[Dict[str, Any]], fraction: float = 0.15, seed: int = 42
) -> List[Dict[str, Any]]:
    """
    Lightweight augmentation applied strictly to the training split.
    Adds informal/noisy variants so DistilBERT handles casual customer phrasing better.
    """
    rng = random.Random(seed)
    augmented = list(records)
    sample_count = int(len(records) * fraction)
    for rec in rng.sample(records, min(sample_count, len(records))):
        variant = _make_informal_variant(rec["text"], rng)
        if variant and variant != rec["text"]:
            augmented.append(
                {
                    "text": variant,
                    "label": rec["label"],
                    "intent": rec["intent"],
                    "augmented": True,
                }
            )
    rng.shuffle(augmented)
    return augmented


if __name__ == "__main__":
    prof = prepare_splits()
    print(json.dumps(prof, indent=2))
