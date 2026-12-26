import unittest
import numpy as np

from src.calibration import (
    compute_confident_error_rate,
    compute_nll,
    fit_temperature_np,
    intent_to_queue,
    mask_pii,
    route_prediction,
    softmax_np,
)


class TestIntentFitCalibration(unittest.TestCase):
    def test_auto_route_high_conf_clear_margin(self):
        id2label = {i: f"intent_{i}" for i in range(10)}
        id2label[0] = "card_arrival"
        id2label[1] = "card_delivery_estimate"
        probs = np.array([0.88, 0.08, 0.04, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
        res = route_prediction(probs, id2label)
        self.assertEqual(res["decision"], "AUTO_ROUTE")
        self.assertEqual(res["predicted_intent"], "card_arrival")
        self.assertEqual(res["queue"], "Cards & Delivery")

    def test_human_review_narrow_margin(self):
        id2label = {i: f"intent_{i}" for i in range(10)}
        id2label[0] = "card_arrival"
        id2label[1] = "card_delivery_estimate"
        probs = np.array([0.52, 0.44, 0.04, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
        res = route_prediction(probs, id2label)
        self.assertEqual(res["decision"], "HUMAN_REVIEW")
        self.assertIn("Ambiguous", res["reason"])

    def test_escalate_low_confidence(self):
        id2label = {i: f"intent_{i}" for i in range(10)}
        probs = np.full(10, 0.10, dtype=np.float64)
        res = route_prediction(probs, id2label)
        self.assertEqual(res["decision"], "ESCALATE_HUMAN")

    def test_temperature_scaling_reduces_or_keeps_nll(self):
        rng = np.random.default_rng(7)
        logits = rng.normal(0, 3.0, size=(100, 5))
        labels = np.argmax(logits, axis=1)
        labels[:20] = (labels[:20] + 1) % 5
        t = fit_temperature_np(logits, labels)
        self.assertGreater(t, 0.3)
        nll_raw = compute_nll(softmax_np(logits, 1.0), labels)
        nll_cal = compute_nll(softmax_np(logits, t), labels)
        self.assertLessEqual(nll_cal, nll_raw + 1e-6)

    def test_confident_error_rate_and_queue_map(self):
        probs = np.array([[0.90, 0.10], [0.95, 0.05]])
        labels = np.array([0, 1])  # second one predicts 0 with 0.95 conf when true is 1
        stats = compute_confident_error_rate(probs, labels, threshold=0.80)
        self.assertEqual(stats["wrong_confident_count"], 1)
        self.assertEqual(intent_to_queue("refund_not_showing_up"), "Refunds & Disputes")

    def test_mask_pii_banking_secrets_and_iban(self):
        masked, redactions = mask_pii(
            "My card 4532 8810 2291 0041 was used, OTP 482910 and IBAN GB29NWBK60161331926819"
        )
        self.assertIn("[CARD_MASKED]", masked)
        self.assertIn("[SECRET_MASKED]", masked)
        self.assertIn("[IBAN_MASKED]", masked)
        self.assertIn("card", redactions)
        self.assertIn("otp_pin_cvv", redactions)
        self.assertIn("iban", redactions)

    def test_p0_fraud_guardrail_overrides_high_conf_auto_route(self):
        id2label = {i: f"intent_{i}" for i in range(10)}
        id2label[0] = "compromised_card"
        id2label[1] = "card_arrival"
        probs = np.array([0.92, 0.04, 0.04, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
        res = route_prediction(probs, id2label, text="someone stole my card")
        self.assertEqual(res["decision"], "ESCALATE_HUMAN")
        self.assertTrue(res["risk_override"])
        self.assertTrue(res["sla"].startswith("P0"))
        self.assertIn("Freeze card/account", res["next_action"])

    def test_compound_multi_queue_detection(self):
        id2label = {i: f"intent_{i}" for i in range(10)}
        id2label[0] = "declined_card_payment"  # Transfers & Payments
        id2label[1] = "refund_not_showing_up"  # Refunds & Disputes
        probs = np.array([0.55, 0.35, 0.10, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
        res = route_prediction(probs, id2label)
        self.assertTrue(res["compound_issue"])
        self.assertEqual(res["secondary_queue"], "Refunds & Disputes")


if __name__ == "__main__":
    unittest.main()
