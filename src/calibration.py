"""
Calibration, uncertainty estimation, and support-routing logic for IntentFit (PS-02).
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Tuple

import numpy as np


P0_KEYWORDS = ("compromised", "lost_or_stolen", "card_swallowed", "terminated", "unable_to_login")
P1_KEYWORDS = (
    "failed_transfer",
    "pending_card_payment",
    "pending_transfer",
    "declined",
    "reverted",
    "wrong_amount",
    "twice",
    "not_received",
    "not_recognised",
    "cash_not_dispensed",
)

CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")
SECRET_CODE_RE = re.compile(r"\b(?:otp|pin|cvv|cvc|passcode)\s*(?:is|:|=|#)?\s*\d{3,8}\b", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s\-]{8,13}\d)(?!\w)")
URGENT_RISK_TEXT_RE = re.compile(
    r"\b(?:fraud|scam|scammed|hacked|stolen|compromised|unauthori[sz]ed|phishing)\b",
    re.IGNORECASE,
)


def mask_pii(text: str) -> Tuple[str, List[str]]:
    """Mask card numbers, IBANs, OTP/PIN/CVV codes, emails, and phone numbers before inference/logging."""
    redactions: List[str] = []
    masked = text
    if EMAIL_RE.search(masked):
        masked = EMAIL_RE.sub("[EMAIL_MASKED]", masked)
        redactions.append("email")
    if IBAN_RE.search(masked):
        masked = IBAN_RE.sub("[IBAN_MASKED]", masked)
        redactions.append("iban")
    if CARD_RE.search(masked):
        masked = CARD_RE.sub("[CARD_MASKED]", masked)
        redactions.append("card")
    if SECRET_CODE_RE.search(masked):
        masked = SECRET_CODE_RE.sub("[SECRET_MASKED]", masked)
        redactions.append("otp_pin_cvv")
    if PHONE_RE.search(masked):
        masked = PHONE_RE.sub("[PHONE_MASKED]", masked)
        redactions.append("phone")
    return masked, redactions


def intent_to_sla(intent_name: str) -> str:
    """Assign fintech operational SLA priority for an intent."""
    lower = intent_name.lower()
    if any(kw in lower for kw in P0_KEYWORDS):
        return "P0 · CRITICAL (< 2 min)"
    if any(kw in lower for kw in P1_KEYWORDS):
        return "P1 · HIGH (< 15 min)"
    return "P2 · STANDARD"


# Map the 77 BANKING77 intents into 7 realistic fintech support queues.
QUEUE_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("Cards & Delivery", ("card", "pin", "contactless", "apple_pay", "virtual_card", "visa", "mastercard")),
    ("Refunds & Disputes", ("refund", "reverted", "chargeback", "compromised", "not_recognised", "wrong_amount", "twice")),
    ("Transfers & Payments", ("transfer", "payment", "beneficiary", "direct_debit", "standing_order", "declined")),
    ("Cash & ATM", ("cash_withdrawal", "atm")),
    ("Top-Up & Balances", ("top_up", "balance", "pending_top_up", "auto_top_up")),
    ("Fees & Exchange Rates", ("fee", "charge", "exchange_rate", "fiat", "currency", "country_support")),
    ("Account Access & Identity", ("passcode", "verify", "identity", "terminate", "age_limit", "edit_personal", "lost_or_stolen", "why_verify")),
]


QUEUE_PLAYBOOKS: Dict[str, str] = {
    "Cards & Delivery": "Verify card status & shipping tracker; offer instant virtual card if physical delivery is delayed.",
    "Refunds & Disputes": "Check merchant settlement status & provisional credit eligibility; confirm chargeback window.",
    "Transfers & Payments": "Inspect payment rail reference (FPS/SEPA/SWIFT) and check for beneficiary or compliance hold.",
    "Cash & ATM": "Check ATM dispense reversal log; if debited without cash, initiate auto-reconciliation dispute.",
    "Top-Up & Balances": "Verify source funding rail & pending authorization hold; refresh ledger balance.",
    "Fees & Exchange Rates": "Show applied FX spread/fee breakdown; check plan tier for fee-waiver eligibility.",
    "Account Access & Identity": "Trigger step-up KYC/passcode reset link; never share account details before verification.",
    "General Banking Support": "Review customer context and confirm intent before assigning specialist queue.",
}


def intent_to_playbook(intent_name: str, sla: str, decision: str) -> str:
    """Return a concise 1-line operational SOP / next-best-action for support staff."""
    if sla.startswith("P0"):
        return "Freeze card/account immediately, verify last 5 authorizations, and open a priority fraud case."
    if decision == "ESCALATE_HUMAN":
        return "Out-of-scope or multi-issue request: greet customer, clarify core banking need, and route manually."
    queue = intent_to_queue(intent_name)
    return QUEUE_PLAYBOOKS.get(queue, QUEUE_PLAYBOOKS["General Banking Support"])


def intent_to_queue(intent_name: str) -> str:
    """Assign an operational support queue for a BANKING77 intent label."""
    lower = intent_name.lower()
    for queue_name, keywords in QUEUE_RULES:
        if any(kw in lower for kw in keywords):
            return queue_name
    return "General Banking Support"


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable temperature-scaled softmax over the last axis."""
    scaled = logits / max(float(temperature), 1e-4)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) across equal-width confidence bins."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    ece = 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count > 0:
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (count / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_nll(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute mean negative log-likelihood (cross-entropy)."""
    eps = 1e-12
    idx = np.arange(len(labels))
    true_probs = np.clip(probs[idx, labels], eps, 1.0)
    return float(-np.mean(np.log(true_probs)))


def compute_confident_error_rate(
    probs: np.ndarray, labels: np.ndarray, threshold: float = 0.80
) -> Dict[str, Any]:
    """Measure how often the model is high-confidence (>= threshold) yet wrong."""
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    high_conf = confidences >= threshold
    wrong_and_confident = high_conf & (preds != labels)
    total = len(labels)
    high_conf_count = int(np.sum(high_conf))
    wrong_conf_count = int(np.sum(wrong_and_confident))
    return {
        "threshold": threshold,
        "high_conf_count": high_conf_count,
        "wrong_confident_count": wrong_conf_count,
        "confident_error_rate_overall": round(wrong_conf_count / max(total, 1), 4),
        "error_rate_among_high_conf": round(wrong_conf_count / max(high_conf_count, 1), 4),
    }


def fit_temperature_np(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """
    Find scalar temperature T > 0 minimizing validation NLL via grid + golden-section search.
    Uses only validation logits (never test data).
    """
    # Coarse grid search over [0.4, 4.0]
    grid = np.linspace(0.4, 4.0, 73)
    best_t = 1.0
    best_nll = float("inf")
    for t in grid:
        nll = compute_nll(softmax_np(val_logits, float(t)), val_labels)
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)

    # Fine local search around best_t
    lo = max(0.25, best_t - 0.15)
    hi = best_t + 0.15
    for t in np.linspace(lo, hi, 61):
        nll = compute_nll(softmax_np(val_logits, float(t)), val_labels)
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(float(best_t), 4)


def route_prediction(
    probs_1d: np.ndarray,
    id2label: Dict[int, str],
    auto_conf_threshold: float = 0.72,
    escalate_conf_threshold: float = 0.45,
    margin_threshold: float = 0.22,
    entropy_threshold: float = 0.55,
    text: str = "",
) -> Dict[str, Any]:
    """
    Convert calibrated class probabilities into an actionable support-routing decision.
    Separates confident predictions (AUTO_ROUTE) from ambiguous (HUMAN_REVIEW)
    and low-confidence / out-of-scope / P0-risk (ESCALATE_HUMAN) requests.
    """
    num_classes = len(probs_1d)
    top_indices = np.argsort(-probs_1d)[:3]
    top1_idx, top2_idx = int(top_indices[0]), int(top_indices[1])
    top1_prob = float(probs_1d[top1_idx])
    top2_prob = float(probs_1d[top2_idx])
    margin = top1_prob - top2_prob

    clipped = np.clip(probs_1d, 1e-12, 1.0)
    entropy = float(-np.sum(clipped * np.log(clipped)))
    norm_entropy = entropy / math.log(max(num_classes, 2))

    top1_label = id2label[top1_idx]
    top2_label = id2label[top2_idx]
    top1_queue = intent_to_queue(top1_label)
    top2_queue = intent_to_queue(top2_label)
    sla = intent_to_sla(top1_label)
    risk_override = False
    compound_issue = top1_queue != top2_queue and top2_prob >= 0.15
    secondary_queue = top2_queue if compound_issue else None

    if sla.startswith("P0") or (text and URGENT_RISK_TEXT_RE.search(text)):
        sla = "P0 · CRITICAL (< 2 min)"
        decision = "ESCALATE_HUMAN"
        risk_override = True
        reason = (
            f"P0 Fraud/Security guardrail triggered ({top1_prob:.1%} '{top1_label}') — "
            "bypassing auto-route for immediate specialist verification (< 2 min SLA)."
        )
    elif top1_prob < escalate_conf_threshold or norm_entropy > entropy_threshold:
        decision = "ESCALATE_HUMAN"
        if norm_entropy > entropy_threshold and top1_prob < escalate_conf_threshold:
            reason = (
                f"Low confidence ({top1_prob:.1%}) and high uncertainty "
                f"(entropy {norm_entropy:.2f}). Likely out-of-scope or multi-issue query."
            )
        elif top1_prob < escalate_conf_threshold:
            reason = (
                f"Top confidence ({top1_prob:.1%}) is below escalation floor "
                f"({escalate_conf_threshold:.0%}). Escalating to human specialist."
            )
        else:
            reason = (
                f"High predictive entropy ({norm_entropy:.2f} > {entropy_threshold:.2f}) "
                f"across multiple intents. Escalating to avoid misrouting."
            )
    elif top1_prob < auto_conf_threshold or margin < margin_threshold:
        decision = "HUMAN_REVIEW"
        if margin < margin_threshold:
            reason = (
                f"Ambiguous between '{top1_label}' ({top1_prob:.1%}) and "
                f"'{top2_label}' ({top2_prob:.1%}) — margin {margin:.1%} < {margin_threshold:.0%}. "
                "Sending top suggestions for 1-click agent confirmation."
            )
        else:
            reason = (
                f"Moderate confidence ({top1_prob:.1%} < {auto_conf_threshold:.0%}). "
                "Flagged for quick human verification."
            )
    else:
        decision = "AUTO_ROUTE"
        reason = (
            f"High calibrated confidence ({top1_prob:.1%}) and clear margin "
            f"(+{margin:.1%} over '{top2_label}'). Safe for direct queue routing."
        )

    candidates = [
        {
            "intent": id2label[int(idx)],
            "queue": intent_to_queue(id2label[int(idx)]),
            "probability": round(float(probs_1d[int(idx)]), 4),
        }
        for idx in top_indices
    ]

    return {
        "decision": decision,
        "predicted_intent": top1_label,
        "queue": top1_queue,
        "sla": sla,
        "risk_override": risk_override,
        "compound_issue": compound_issue,
        "secondary_queue": secondary_queue,
        "next_action": intent_to_playbook(top1_label, sla, decision),
        "confidence": round(top1_prob, 4),
        "margin": round(margin, 4),
        "normalized_entropy": round(norm_entropy, 4),
        "reason": reason,
        "top_candidates": candidates,
    }


def selective_accuracy_table(
    probs: np.ndarray, labels: np.ndarray
) -> List[Dict[str, Any]]:
    """Compute coverage vs accuracy across auto-route confidence thresholds."""
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    n = len(labels)
    rows: List[Dict[str, Any]] = []
    for thr in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90):
        mask = confidences >= thr
        count = int(np.sum(mask))
        cov = count / max(n, 1)
        acc = float(np.mean(preds[mask] == labels[mask])) if count > 0 else 0.0
        rows.append(
            {
                "confidence_threshold": thr,
                "auto_routed_count": count,
                "human_review_count": n - count,
                "coverage": round(cov, 4),
                "selective_accuracy": round(acc, 4),
            }
        )
    return rows
