# IntentFit — Team Hawkvzon (`NU-26`)

**NavUtkarsh X Leo Club of Tarapur Hackathon · Round 2 / Grand Finale (Dec 26, 2026)**  
**Problem Statement:** PS-02 — *IntentFit: Adapting a Model to Understand Customer Requests*

## Team Members
- Dubey Abhijeet (Team Leader)
- Shiva Pramesh Pandey
- Keval Sanjay Shinde
- uzaif   shaikh

---

## What IntentFit Solves
A financial technology startup receives informal, overlapping, and sometimes out-of-scope customer messages across 77 banking support intents (`PolyAI/banking77`). High headline accuracy alone still causes **confident wrong guesses** and **unnecessary handoffs**.

IntentFit adapts **`distilbert/distilbert-base-uncased`** with:
1. **Strict Split Discipline:** `PolyAI/banking77` `train` (`10,003`) is stratified-split `85% / 15%` (`8,502` train / `1,501` val, `seed=42`). The `3,080` `test` split is kept strictly untouched until final evaluation.
2. **Domain Adaptation:** Fine-tuned DistilBERT (`epochs=3`, `max_length=64`, `label_smoothing=0.05`, cosine LR schedule, `15%` training-only informal phrasing augmentation), selecting best checkpoint by `val_macro_f1`.
3. **Validation Temperature Calibration:** Fits scalar temperature **`T = 0.56`** on `val` logits to minimize NLL, cutting Expected Calibration Error (ECE) from **`0.3070` → `0.0236`** and NLL from **`0.8489` → `0.5114`**.
4. **3-Tier Uncertainty-Aware Support Routing:**
   - **`AUTO_ROUTE`**: `confidence >= 72%`, `margin >= 22%`, `norm_entropy <= 0.55` → direct queue routing (**`94.58%` accuracy** across **`78.44%`** of test traffic).
   - **`HUMAN_REVIEW`**: narrow top-1/top-2 margin or moderate confidence → 1-click agent verification with top-3 candidates.
   - **`ESCALATE_HUMAN`**: low confidence (`< 45%`) or high entropy (`> 0.55`) → immediate specialist escalation.

---

## Measured Results (Held-Out Test Split · 3,080 Messages)

| Model / Stage | Accuracy | Macro-F1 | NLL | ECE |
| :--- | :---: | :---: | :---: | :---: |
| Pretrained DistilBERT (Untuned Head) | 1.14% | 0.0008 | 4.3498 | 0.0057 |
| TF-IDF + Logistic Regression | 88.25% | 0.8825 | 0.7716 | 0.2720 |
| Fine-Tuned DistilBERT (`T = 1.0`) | 86.20% | 0.8545 | 0.8489 | 0.3070 |
| **IntentFit DistilBERT (Calibrated `T = 0.56`)** | **86.20%** | **0.8545** | **0.5114** | **0.0236** |

- **Selective Auto-Route Accuracy:** **`94.58%`** at **`78.44%`** coverage (`2,416` auto-routed, `462` human review, `202` escalated).
- **CPU Throughput Scaling:** `37.4 req/s` (`26.72 ms/req` at `batch=1`) → **`151.1 req/s`** (`6.62 ms/req` at `batch=32`).

---

## Project Structure
- `src/data_prep.py` — Stratified `85/15` train/val split + `data_profile.json` + training-only augmentation
- `src/calibration.py` — Temperature scaling, ECE/NLL/confident-error metrics, and 3-tier routing policy
- `src/train.py` — Baseline comparisons, DistilBERT fine-tuning, calibration, error analysis, and throughput benchmark
- `server.py` + `public/` — Live Support Router, Before-vs-After Evidence dashboard, and Batch Scaling simulator
- `tests/test_intentfit.py` — Unit tests for calibration and routing logic

## Run Locally
```bash
pip install -r requirements.txt
python -m src.data_prep
python -m src.train --epochs 3 --batch-size 32 --max-len 64
python -m unittest tests/test_intentfit.py -v
python server.py
```
Open **`http://127.0.0.1:8050`**.
