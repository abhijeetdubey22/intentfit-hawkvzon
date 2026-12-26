const $ = (id) => document.getElementById(id);

const DECISION_LABELS = {
  AUTO_ROUTE: "AUTO-ROUTE — High Confidence, Direct Queue Assignment",
  HUMAN_REVIEW: "HUMAN REVIEW — Ambiguous Top Candidates (1-Click Agent Check)",
  ESCALATE_HUMAN: "ESCALATE TO HUMAN — Low Confidence / Out-of-Scope",
};

function slaClass(sla) {
  if (!sla) return "sla-p2";
  if (sla.startsWith("P0")) return "sla-p0";
  if (sla.startsWith("P1")) return "sla-p1";
  return "sla-p2";
}

async function confirmTicket(ticketId, approvedIntent) {
  const res = await fetch("/api/review-confirm", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ticket_id: ticketId, approved_intent: approvedIntent }),
  });
  if (res.ok) {
    await loadReviewQueue();
  }
}

async function loadReviewQueue() {
  try {
    const res = await fetch("/api/review-queue");
    if (!res.ok) return;
    const data = await res.json();
    const s = data.stats;
    $("kpiTotal").textContent = s.total_processed;
    $("kpiAuto").textContent = s.auto_routed;
    $("kpiFlagged").textContent = s.human_review + s.escalated;
    $("kpiConfirmed").textContent = s.agent_confirmed;

    const pendingCount = data.queue.filter((t) => t.status === "PENDING").length;
    $("reviewTabCount").textContent = pendingCount;

    const list = $("reviewList");
    if (!data.queue.length) {
      $("reviewEmpty").classList.remove("hidden");
      list.innerHTML = "";
      return;
    }
    $("reviewEmpty").classList.add("hidden");
    list.innerHTML = "";
    data.queue.forEach((t) => {
      const card = document.createElement("div");
      card.className = "review-card";
      const btns =
        t.status === "PENDING"
          ? t.top_candidates
              .map(
                (c) =>
                  `<button class="btn-confirm" data-tkt="${t.ticket_id}" data-intent="${c.intent}">Confirm: ${c.intent} (${pct(c.probability)})</button>`
              )
              .join("")
          : `<span class="pill decision-AUTO_ROUTE">CONFIRMED: ${t.approved_intent}</span>`;
      card.innerHTML = `
        <div class="review-head">
          <div>
            <strong>${t.ticket_id}</strong>
            <span class="pill decision-${t.decision}">${t.decision}</span>
            <span class="sla-badge ${slaClass(t.sla)}">${t.sla}</span>
          </div>
          <span class="muted small">${t.queue}</span>
        </div>
        <div class="review-msg">"${t.message}"</div>
        <div class="review-btns">${btns}</div>
      `;
      list.appendChild(card);
    });
    list.querySelectorAll(".btn-confirm").forEach((b) => {
      b.addEventListener("click", () => confirmTicket(b.dataset.tkt, b.dataset.intent));
    });
  } catch {
    // ignore
  }
}

function pct(val) {
  return `${(Number(val) * 100).toFixed(1)}%`;
}
// Tabs
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// Health check
async function loadHealth() {
  const pill = $("healthPill");
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.model_ready) {
      pill.textContent = `DistilBERT Ready · T=${data.temperature} (${data.device})`;
      pill.className = "status-pill ready";
    } else {
      pill.textContent = "Model Not Trained Yet";
      pill.className = "status-pill warn";
    }
  } catch {
    pill.textContent = "Server Offline";
    pill.className = "status-pill warn";
  }
}

// Route single message
async function routeMessage(text) {
  const msg = (text ?? $("msgInput").value).trim();
  if (!msg) return;
  $("routeBtn").disabled = true;
  $("routeBtn").textContent = "Routing...";
  try {
    const res = await fetch("/api/route", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: msg }),
    });
    const data = await res.json();
    if (!res.ok) {
      alert(data.error || "Routing failed");
      return;
    }
    $("resultEmpty").classList.add("hidden");
    $("resultBody").classList.remove("hidden");

    const banner = $("decisionBanner");
    banner.className = `decision-banner decision-${data.decision}`;
    banner.textContent = DECISION_LABELS[data.decision] || data.decision;

    $("predIntent").textContent = data.predicted_intent;
    $("predQueue").textContent = data.queue;
    $("predSla").textContent = data.sla || "P2 · STANDARD";
    $("predSla").className = `sla-badge ${slaClass(data.sla)}`;
    if (data.pii_redacted && data.pii_redacted.length) {
      $("piiBox").classList.remove("hidden");
      $("piiBox").textContent = `PII Masked (${data.pii_redacted.join(", ")}): "${data.message}"`;
    } else {
      $("piiBox").classList.add("hidden");
    }
    if (data.compound_issue && data.secondary_queue) {
      $("compoundBox").classList.remove("hidden");
      $("compoundBox").textContent = `Compound Multi-Queue Alert: Secondary intent maps to "${data.secondary_queue}".`;
    } else {
      $("compoundBox").classList.add("hidden");
    }
    $("mConf").textContent = pct(data.confidence);
    $("mMargin").textContent = pct(data.margin);
    $("mEntropy").textContent = Number(data.normalized_entropy).toFixed(2);
    $("reasonBox").textContent = data.reason;
    if (data.next_action) {
      $("playbookBox").classList.remove("hidden");
      $("playbookBox").textContent = `Agent Playbook: ${data.next_action}`;
    } else {
      $("playbookBox").classList.add("hidden");
    }
    $("latencyTag").textContent = `Inference: ${data.latency_ms} ms (T=${data.temperature})`;

    const list = $("candidatesList");
    list.innerHTML = "";
    data.top_candidates.forEach((c) => {
      const div = document.createElement("div");
      div.className = "cand-row";
      const confirmBtn = data.ticket_id
        ? `<button class="btn-confirm" data-tkt="${data.ticket_id}" data-intent="${c.intent}">1-Click Confirm</button>`
        : "";
      div.innerHTML = `
        <div class="cand-top">
          <span>${c.intent} <span class="muted small">(${c.queue})</span></span>
          <span class="cand-actions"><span>${pct(c.probability)}</span>${confirmBtn}</span>
        </div>
        <div class="bar-bg"><div class="bar-fill" style="width:${Math.round(c.probability * 100)}%"></div></div>
      `;
      list.appendChild(div);
    });
    list.querySelectorAll(".btn-confirm").forEach((b) => {
      b.addEventListener("click", async () => {
        await confirmTicket(b.dataset.tkt, b.dataset.intent);
        b.textContent = "Confirmed!";
        b.disabled = true;
      });
    });
    await loadReviewQueue();
  } finally {
    $("routeBtn").disabled = false;
    $("routeBtn").textContent = "Route Message";
  }
}

$("routeBtn").addEventListener("click", () => routeMessage());
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("msgInput").value = chip.dataset.msg;
    routeMessage(chip.dataset.msg);
  });
});

// Load evaluation report
async function loadReport() {
  try {
    const res = await fetch("/api/report");
    if (!res.ok) {
      $("evidenceLoading").textContent = "Evaluation report not generated yet. Run `python -m src.train`.";
      return;
    }
    const r = await res.json();
    $("evidenceLoading").classList.add("hidden");
    $("evidenceContent").classList.remove("hidden");

    const compBody = $("comparisonTable").querySelector("tbody");
    compBody.innerHTML = "";
    r.comparisons.forEach((row, idx) => {
      const tr = document.createElement("tr");
      if (idx === r.comparisons.length - 1) tr.className = "highlight-row";
      tr.innerHTML = `
        <td>${row.name}</td>
        <td>${pct(row.accuracy)}</td>
        <td>${pct(row.macro_f1)}</td>
        <td>${Number(row.nll).toFixed(4)}</td>
        <td>${Number(row.ece).toFixed(4)}</td>
        <td>${pct(row.confident_error_rate)}</td>
      `;
      compBody.appendChild(tr);
    });

    const selBody = $("selectiveTable").querySelector("tbody");
    selBody.innerHTML = "";
    r.selective_accuracy.forEach((row) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>&ge; ${pct(row.confidence_threshold)}</td>
        <td>${row.auto_routed_count}</td>
        <td>${row.human_review_count}</td>
        <td>${pct(row.coverage)}</td>
        <td>${pct(row.selective_accuracy)}</td>
      `;
      selBody.appendChild(tr);
    });

    const confBody = $("confusedTable").querySelector("tbody");
    confBody.innerHTML = "";
    r.top_confused_pairs.forEach((row) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${row.true_intent}</td>
        <td>${row.predicted_intent}</td>
        <td>${row.count}</td>
      `;
      confBody.appendChild(tr);
    });

    const dp = r.data_profile;
    $("splitSummaryGrid").innerHTML = `
      <div class="metric-tile"><div class="label-sm">Train Split (85%)</div><div class="metric-val">${dp.train_split_size}</div></div>
      <div class="metric-tile"><div class="label-sm">Val Split (15%)</div><div class="metric-val">${dp.val_split_size}</div></div>
      <div class="metric-tile"><div class="label-sm">Untouched Test Split</div><div class="metric-val">${dp.test_split_size}</div></div>
      <div class="metric-tile"><div class="label-sm">Calibrated Temp (T)</div><div class="metric-val">${r.temperature}</div></div>
    `;

    const tp = r.throughput_benchmark;
    $("throughputBox").innerHTML = Object.entries(tp)
      .map(
        ([k, v]) => `
        <div class="metric-tile">
          <div class="label-sm">${k.replace("_", " ").toUpperCase()}</div>
          <div class="metric-val">${v.requests_per_sec} req/s</div>
          <div class="muted small">${v.ms_per_request} ms / msg</div>
        </div>`
      )
      .join("");
  } catch (err) {
    $("evidenceLoading").textContent = `Could not load report: ${err}`;
  }
}

// Batch simulation
$("batchBtn").addEventListener("click", async () => {
  const lines = $("batchInput").value
    .split("\n")
    .map((s) => s.trim())
    .filter(Boolean);
  if (!lines.length) return;
  $("batchBtn").disabled = true;
  $("batchBtn").textContent = "Running...";
  try {
    const res = await fetch("/api/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: lines }),
    });
    const data = await res.json();
    if (!res.ok) {
      alert(data.error || "Batch failed");
      return;
    }
    const autoCnt = data.results.filter((x) => x.decision === "AUTO_ROUTE").length;
    const revCnt = data.results.length - autoCnt;
    $("bTotal").textContent = data.count;
    $("bAuto").textContent = `${autoCnt} (${Math.round((autoCnt / data.count) * 100)}%)`;
    $("bReview").textContent = `${revCnt} (${Math.round((revCnt / data.count) * 100)}%)`;
    $("bLatency").textContent = `${data.total_latency_ms} ms`;

    const tbody = $("batchTable").querySelector("tbody");
    tbody.innerHTML = "";
    data.results.forEach((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${r.message}</td>
        <td><span class="pill decision-${r.decision}">${r.decision}</span></td>
        <td>${r.predicted_intent}</td>
        <td>${r.queue}</td>
        <td>${pct(r.confidence)}</td>
        <td>${pct(r.margin)}</td>
      `;
      tbody.appendChild(tr);
    });
  } finally {
    $("batchBtn").disabled = false;
    $("batchBtn").textContent = "Run Batch Routing";
    await loadReviewQueue();
  }
});

loadHealth();
loadReport();
loadReviewQueue();
