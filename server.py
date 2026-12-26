"""
IntentFit (PS-02) Live Support Routing Prototype Server.
Serves the interactive web UI and real-time DistilBERT + calibration routing APIs.
"""
from __future__ import annotations

import json
import os
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.calibration import intent_to_queue, intent_to_sla, mask_pii, route_prediction, softmax_np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PUBLIC_DIR = os.path.join(BASE_DIR, "public")
MODEL_DIR = os.path.join(BASE_DIR, "models", "intentfit-distilbert")
REPORT_PATH = os.path.join(BASE_DIR, "artifacts", "evaluation_report.json")
FEEDBACK_PATH = os.path.join(BASE_DIR, "data", "feedback_log.jsonl")

STATE_LOCK = threading.Lock()
OPS_STATS: Dict[str, int] = {
    "total_processed": 0,
    "auto_routed": 0,
    "human_review": 0,
    "escalated": 0,
    "agent_confirmed": 0,
}
REVIEW_QUEUE: List[Dict[str, Any]] = []
NEXT_TICKET_NUM = 1001


class IntentFitEngine:
    def __init__(self) -> None:
        self.ready = False
        self.error: str | None = None
        self.temperature = 1.0
        self.thresholds: Dict[str, float] = {
            "auto_conf_threshold": 0.72,
            "escalate_conf_threshold": 0.45,
            "margin_threshold": 0.22,
            "entropy_threshold": 0.55,
        }
        self.id2label: Dict[int, str] = {}
        self.tokenizer: Any = None
        self.model: Any = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load()

    def _load(self) -> None:
        if not os.path.exists(os.path.join(MODEL_DIR, "config.json")):
            self.error = "Fine-tuned model not found yet. Run `python -m src.train` first."
            return
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
            self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(self.device)
            self.model.eval()
            self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
            cfg_path = os.path.join(MODEL_DIR, "intentfit_config.json")
            if os.path.exists(cfg_path):
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                self.temperature = float(cfg.get("temperature", 1.0))
                for key in self.thresholds:
                    if key in cfg:
                        self.thresholds[key] = float(cfg[key])
            self.ready = True
            self.error = None
        except Exception as exc:
            self.ready = False
            self.error = str(exc)

    @torch.no_grad()
    def predict_batch(self, messages: List[str]) -> Dict[str, Any]:
        if not self.ready:
            raise RuntimeError(self.error or "Model is not loaded.")
        masked_pairs = [mask_pii(m) for m in messages]
        clean_messages = [p[0] for p in masked_pairs]

        t0 = time.perf_counter()
        enc = self.tokenizer(
            clean_messages,
            truncation=True,
            padding=True,
            max_length=64,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        logits = self.model(**enc).logits.cpu().numpy()
        probs = softmax_np(logits, temperature=self.temperature)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        results = []
        for idx, (masked_msg, redactions) in enumerate(masked_pairs):
            routed = route_prediction(
                probs[idx],
                self.id2label,
                auto_conf_threshold=self.thresholds["auto_conf_threshold"],
                escalate_conf_threshold=self.thresholds["escalate_conf_threshold"],
                margin_threshold=self.thresholds["margin_threshold"],
                entropy_threshold=self.thresholds["entropy_threshold"],
                text=masked_msg,
            )
            routed["message"] = masked_msg
            routed["pii_redacted"] = redactions
            results.append(routed)

        return {
            "count": len(results),
            "total_latency_ms": round(elapsed_ms, 2),
            "ms_per_message": round(elapsed_ms / max(len(results), 1), 2),
            "temperature": self.temperature,
            "results": results,
        }


ENGINE = IntentFitEngine()


class IntentFitHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, filename: str, content_type: str) -> None:
        path = os.path.join(PUBLIC_DIR, filename)
        if not os.path.isfile(path):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {filename}"})
            return
        with open(path, "rb") as f:
            data = f.read()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/" or path == "/index.html":
            self._send_file("index.html", "text/html; charset=utf-8")
        elif path == "/styles.css":
            self._send_file("styles.css", "text/css; charset=utf-8")
        elif path == "/app.js":
            self._send_file("app.js", "application/javascript; charset=utf-8")
        elif path == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "model_ready": ENGINE.ready,
                    "error": ENGINE.error,
                    "temperature": ENGINE.temperature,
                    "device": str(ENGINE.device),
                },
            )
        elif path == "/api/report":
            if not os.path.isfile(REPORT_PATH):
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "Evaluation report not generated yet. Run `python -m src.train`."},
                )
                return
            with open(REPORT_PATH, "r", encoding="utf-8") as f:
                self._send_json(HTTPStatus.OK, json.load(f))
        elif path == "/api/review-queue":
            with STATE_LOCK:
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "stats": dict(OPS_STATS),
                        "queue": list(reversed(REVIEW_QUEUE)),
                    },
                )
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            data = json.loads(body)
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return

        if path == "/api/route":
            global NEXT_TICKET_NUM
            msg = str(data.get("message", "")).strip()
            if not msg:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Message cannot be empty."})
                return
            try:
                out = ENGINE.predict_batch([msg])
                item = out["results"][0]
                item["latency_ms"] = out["total_latency_ms"]
                item["temperature"] = out["temperature"]
                with STATE_LOCK:
                    OPS_STATS["total_processed"] += 1
                    if item["decision"] == "AUTO_ROUTE":
                        OPS_STATS["auto_routed"] += 1
                    else:
                        if item["decision"] == "HUMAN_REVIEW":
                            OPS_STATS["human_review"] += 1
                        else:
                            OPS_STATS["escalated"] += 1
                        ticket_id = f"TKT-{NEXT_TICKET_NUM}"
                        NEXT_TICKET_NUM += 1
                        item["ticket_id"] = ticket_id
                        REVIEW_QUEUE.append(
                            {
                                "ticket_id": ticket_id,
                                "message": item["message"],
                                "decision": item["decision"],
                                "predicted_intent": item["predicted_intent"],
                                "queue": item["queue"],
                                "sla": item["sla"],
                                "confidence": item["confidence"],
                                "top_candidates": item["top_candidates"],
                                "status": "PENDING",
                                "approved_intent": None,
                            }
                        )
                self._send_json(HTTPStatus.OK, item)
            except Exception as exc:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
        elif path == "/api/batch":
            raw_msgs = data.get("messages", [])
            msgs = [str(m).strip() for m in raw_msgs if str(m).strip()]
            if not msgs:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Provide at least one message."})
                return
            try:
                out = ENGINE.predict_batch(msgs[:64])
                with STATE_LOCK:
                    for item in out["results"]:
                        OPS_STATS["total_processed"] += 1
                        if item["decision"] == "AUTO_ROUTE":
                            OPS_STATS["auto_routed"] += 1
                        elif item["decision"] == "HUMAN_REVIEW":
                            OPS_STATS["human_review"] += 1
                        else:
                            OPS_STATS["escalated"] += 1
                self._send_json(HTTPStatus.OK, out)
            except Exception as exc:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
        elif path == "/api/review-confirm":
            ticket_id = str(data.get("ticket_id", "")).strip()
            approved_intent = str(data.get("approved_intent", "")).strip()
            if not ticket_id or not approved_intent:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "ticket_id and approved_intent are required."})
                return
            with STATE_LOCK:
                target = next((t for t in REVIEW_QUEUE if t["ticket_id"] == ticket_id), None)
                if not target:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Ticket {ticket_id} not found."})
                    return
                if target["status"] == "PENDING":
                    OPS_STATS["agent_confirmed"] += 1
                target["status"] = "CONFIRMED"
                target["approved_intent"] = approved_intent
                target["queue"] = intent_to_queue(approved_intent)
                target["sla"] = intent_to_sla(approved_intent)
                os.makedirs(os.path.dirname(FEEDBACK_PATH), exist_ok=True)
                with open(FEEDBACK_PATH, "a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "ticket_id": ticket_id,
                                "text": target["message"],
                                "model_top1": target["predicted_intent"],
                                "approved_intent": approved_intent,
                                "ts": int(time.time()),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                self._send_json(HTTPStatus.OK, {"ok": True, "ticket": target})
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def log_message(self, format: str, *args: Any) -> None:
        return


# Top-level entrypoint for Vercel Python runtime (`BaseHTTPRequestHandler` subclass)
handler = IntentFitHandler


def main() -> None:
    port = int(os.environ.get("PORT", "8050"))
    server = ThreadingHTTPServer(("127.0.0.1", port), IntentFitHandler)
    print(f"[IntentFit] Serving on http://127.0.0.1:{port} | Model ready: {ENGINE.ready}")
    server.serve_forever()


if __name__ == "__main__":
    main()
