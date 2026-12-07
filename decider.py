"""Minimal local web UI for testing the Decider model."""

from __future__ import annotations

import argparse
import dataclasses
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any
import webbrowser

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from models.decider import DEFAULT_MLX_MODEL_DIR, DeciderClient, DeciderError  # noqa: E402

_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Decider Tester</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-2: #162032;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --ok: #22c55e;
      --warn: #f59e0b;
      --err: #ef4444;
      --hl: rgba(250, 204, 21, 0.32);
      --hl-border: #facc15;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    .container {
      max-width: 1120px;
      margin: 0 auto;
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .topbar {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }
    .title {
      font-size: 18px;
      font-weight: 700;
      margin-right: 8px;
    }
    .badge {
      font-size: 12px;
      font-weight: 600;
      padding: 4px 10px;
      border-radius: 999px;
      background: #334155;
      color: var(--muted);
    }
    .badge.loaded {
      background: rgba(34, 197, 94, 0.18);
      color: #86efac;
      border: 1px solid rgba(34, 197, 94, 0.35);
    }
    .badge.unloaded {
      background: rgba(148, 163, 184, 0.14);
      color: var(--muted);
      border: 1px solid var(--border);
    }
    .grow { flex: 1; min-width: 220px; }
    input[type="text"], input[type="number"], textarea {
      width: 100%;
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 9px 11px;
      font-size: 14px;
      font-family: inherit;
    }
    textarea {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 13px;
      resize: vertical;
    }
    input:focus, textarea:focus {
      outline: none;
      border-color: var(--accent);
    }
    button {
      background: #334155;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 14px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s ease;
    }
    button:hover:not(:disabled) { background: #475569; }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    button.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
    }
    button.primary:hover:not(:disabled) { background: var(--accent-hover); }
    button.danger {
      background: rgba(239, 68, 68, 0.16);
      border-color: rgba(239, 68, 68, 0.35);
      color: #fca5a5;
    }
    button.danger:hover:not(:disabled) { background: rgba(239, 68, 68, 0.28); }
    .tabs {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }
    .tab {
      padding: 9px 16px;
      border-radius: 8px;
      background: var(--panel);
      border: 1px solid var(--border);
      color: var(--muted);
      font-weight: 600;
    }
    .tab.active {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
    }
    .grid {
      display: grid;
      grid-template-columns: 1.05fr 0.95fr;
      gap: 16px;
    }
    @media (max-width: 860px) {
      .grid { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .label-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 4px;
    }
    label {
      font-size: 13px;
      font-weight: 600;
      color: #cbd5e1;
    }
    .hint {
      font-size: 12px;
      color: var(--muted);
    }
    .row-2 {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }
    .actions {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
      margin-top: 4px;
    }
    .inline-check {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 12px;
      color: var(--muted);
      cursor: pointer;
    }
    .error-box {
      background: rgba(239, 68, 68, 0.14);
      border: 1px solid rgba(239, 68, 68, 0.4);
      color: #fecaca;
      padding: 10px 12px;
      border-radius: 8px;
      font-size: 13px;
      white-space: pre-wrap;
    }
    .summary {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
    }
    .summary-main {
      font-size: 20px;
      font-weight: 700;
    }
    .summary-sub {
      font-size: 13px;
      color: var(--muted);
      margin-top: 4px;
    }
    .prob-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .prob-item {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .prob-head {
      display: flex;
      justify-content: space-between;
      font-size: 13px;
    }
    .bar-track {
      height: 8px;
      background: var(--panel-2);
      border-radius: 999px;
      overflow: hidden;
      border: 1px solid var(--border);
    }
    .bar-fill {
      height: 100%;
      background: var(--accent);
      border-radius: 999px;
    }
    .highlight-box {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 13px;
      white-space: pre-wrap;
      word-break: break-word;
      max-height: 280px;
      overflow: auto;
    }
    mark.span-hl {
      background: var(--hl);
      color: #fef08a;
      border-bottom: 2px solid var(--hl-border);
      border-radius: 3px;
      padding: 1px 0;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    th, td {
      text-align: left;
      padding: 7px 8px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }
    th {
      color: var(--muted);
      font-weight: 600;
      font-size: 12px;
    }
    .mono {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .hidden { display: none !important; }
  </style>
</head>
<body>
  <div class="container">
    <div class="topbar">
      <div class="title">Decider Tester</div>
      <span id="statusBadge" class="badge unloaded">Unloaded</span>
      <div class="grow">
        <input id="modelDirInput" type="text" placeholder="Path to MLX model directory">
      </div>
      <button id="loadBtn" type="button">Load Model</button>
      <button id="unloadBtn" type="button" class="danger">Unload</button>
    </div>

    <div class="tabs" id="modeTabs">
      <button type="button" class="tab active" data-mode="noul">Yes / No (noul)</button>
      <button type="button" class="tab" data-mode="choice">Choice</button>
      <button type="button" class="tab" data-mode="score">Score</button>
      <button type="button" class="tab" data-mode="locate">Locate</button>
    </div>

    <div class="grid">
      <div class="card">
        <div>
          <div class="label-row">
            <label for="stateInput">State (context / text to evaluate)</label>
            <button id="exampleBtn" type="button">Load Example</button>
          </div>
          <textarea id="stateInput" rows="8" placeholder="Paste text, code, or context here..."></textarea>
          <div id="jsonStateRow" style="margin-top: 6px;">
            <label class="inline-check">
              <input id="parseJsonCheck" type="checkbox">
              Parse State as JSON
            </label>
          </div>
        </div>

        <div id="questionBlock">
          <div class="label-row">
            <label for="questionInput">Question / Instructions (optional)</label>
          </div>
          <input id="questionInput" type="text" placeholder="What should the model decide?">
        </div>

        <div id="noulFields" class="row-2">
          <div>
            <div class="label-row">
              <label for="trueDescInput">True description (optional)</label>
            </div>
            <input id="trueDescInput" type="text" placeholder="When the answer is Yes">
          </div>
          <div>
            <div class="label-row">
              <label for="falseDescInput">False description (optional)</label>
            </div>
            <input id="falseDescInput" type="text" placeholder="When the answer is No">
          </div>
        </div>

        <div id="choiceFields" class="hidden">
          <div class="label-row">
            <label for="optionsInput">Options (one per line)</label>
            <span class="hint">Optional description: option :: description</span>
          </div>
          <textarea id="optionsInput" rows="5" placeholder="bug_fix :: Fixing a defect&#10;feature :: Adding new functionality&#10;refactor :: Restructuring code"></textarea>
        </div>

        <div id="scoreFields" class="hidden">
          <div class="label-row">
            <label for="levelsInput">Ordered Levels (low to high, one per line)</label>
          </div>
          <textarea id="levelsInput" rows="4">Poor
Fair
Good
Excellent</textarea>
        </div>

        <div id="locateFields" class="hidden">
          <div class="label-row">
            <label for="locateQueriesInput">Locate Query (one per line for multiple)</label>
          </div>
          <textarea id="locateQueriesInput" rows="3" placeholder="Find the email address or error message"></textarea>
        </div>

        <div class="actions">
          <div id="tempWrap" style="width: 170px;">
            <div class="label-row">
              <label for="tempInput">Temperature</label>
              <span class="hint">blank = default</span>
            </div>
            <input id="tempInput" type="number" step="0.05" min="0" placeholder="default">
          </div>
          <div style="display: flex; gap: 8px; align-items: center;">
            <span class="hint">Ctrl/Cmd + Enter to run</span>
            <button id="runBtn" type="button" class="primary">Run Evaluation</button>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="label-row">
          <label>Result</label>
          <span id="elapsedLabel" class="hint"></span>
        </div>
        <div id="errorBox" class="error-box hidden"></div>
        <div id="resultEmpty" class="hint">Run an evaluation to see model output here.</div>
        <div id="resultContainer" class="hidden" style="display: flex; flex-direction: column; gap: 12px;"></div>
      </div>
    </div>
  </div>

  <script>
    const EXAMPLES = {
      noul: {
        state: "User message: Can you please cancel my subscription and refund the last charge?",
        question: "Is the user asking for a refund?",
        trueDesc: "The user explicitly requests money back or a refund.",
        falseDesc: "The user is not asking for a refund."
      },
      choice: {
        state: "def divide(a, b):\n    return a / b  # Crashes with ZeroDivisionError when b == 0",
        question: "Which task category best fits this code snippet?",
        options: "bug_fix :: Fix a runtime crash or wrong behavior\nfeature :: Implement a brand new capability\ndocs :: Add documentation or comments only"
      },
      score: {
        state: "Response: Your package shipped! Tracking number: 1Z999AA10123456784. Expected delivery is tomorrow by 5 PM.",
        question: "Rate how helpful and clear this customer support reply is.",
        levels: "Unhelpful\nBasic\nHelpful\nOutstanding"
      },
      locate: {
        state: "Deployment failed on 2026-11-21 at 14:32 UTC.\nHost: prod-api-03\nError: Connection refused to postgres://db.internal:5432/app\nContact on-call: sre-team@example.com",
        queries: "Find the failing database URL\nFind the contact email address"
      }
    };

    let currentMode = "noul";

    const statusBadge = document.getElementById("statusBadge");
    const modelDirInput = document.getElementById("modelDirInput");
    const loadBtn = document.getElementById("loadBtn");
    const unloadBtn = document.getElementById("unloadBtn");
    const runBtn = document.getElementById("runBtn");
    const exampleBtn = document.getElementById("exampleBtn");

    const stateInput = document.getElementById("stateInput");
    const parseJsonCheck = document.getElementById("parseJsonCheck");
    const jsonStateRow = document.getElementById("jsonStateRow");
    const questionBlock = document.getElementById("questionBlock");
    const questionInput = document.getElementById("questionInput");
    const trueDescInput = document.getElementById("trueDescInput");
    const falseDescInput = document.getElementById("falseDescInput");
    const optionsInput = document.getElementById("optionsInput");
    const levelsInput = document.getElementById("levelsInput");
    const locateQueriesInput = document.getElementById("locateQueriesInput");
    const tempInput = document.getElementById("tempInput");

    const noulFields = document.getElementById("noulFields");
    const choiceFields = document.getElementById("choiceFields");
    const scoreFields = document.getElementById("scoreFields");
    const locateFields = document.getElementById("locateFields");
    const tempWrap = document.getElementById("tempWrap");

    const errorBox = document.getElementById("errorBox");
    const resultEmpty = document.getElementById("resultEmpty");
    const resultContainer = document.getElementById("resultContainer");
    const elapsedLabel = document.getElementById("elapsedLabel");

    function setError(msg) {
      if (!msg) {
        errorBox.classList.add("hidden");
        errorBox.textContent = "";
      } else {
        errorBox.textContent = msg;
        errorBox.classList.remove("hidden");
      }
    }

    function setBusy(busy) {
      loadBtn.disabled = busy;
      unloadBtn.disabled = busy;
      runBtn.disabled = busy;
    }

    function updateStatusUI(status) {
      if (status.loaded) {
        statusBadge.textContent = "Loaded (" + (status.backend || "mlx") + " " + (status.bits || 4) + "-bit)";
        statusBadge.className = "badge loaded";
      } else {
        statusBadge.textContent = "Unloaded";
        statusBadge.className = "badge unloaded";
      }
      if (status.default_model_dir && !modelDirInput.value) {
        modelDirInput.value = status.default_model_dir;
      }
    }

    async function apiCall(path, body = null) {
      const opts = body === null
        ? { method: "GET" }
        : {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          };
      const res = await fetch(path, opts);
      const data = await res.json();
      if (!res.ok || !data.ok) {
        throw new Error(data.error || ("Request failed with status " + res.status));
      }
      return data;
    }

    async function refreshStatus() {
      try {
        const data = await apiCall("/api/status");
        updateStatusUI(data.status);
      } catch (err) {
        setError(err.message);
      }
    }

    function switchMode(mode) {
      currentMode = mode;
      document.querySelectorAll("#modeTabs .tab").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.mode === mode);
      });
      noulFields.classList.toggle("hidden", mode !== "noul");
      choiceFields.classList.toggle("hidden", mode !== "choice");
      scoreFields.classList.toggle("hidden", mode !== "score");
      locateFields.classList.toggle("hidden", mode !== "locate");
      questionBlock.classList.toggle("hidden", mode === "locate");
      jsonStateRow.classList.toggle("hidden", mode === "locate");
      tempWrap.classList.toggle("hidden", mode === "locate");
      setError("");
    }

    document.getElementById("modeTabs").addEventListener("click", (e) => {
      const btn = e.target.closest(".tab");
      if (btn) switchMode(btn.dataset.mode);
    });

    exampleBtn.addEventListener("click", () => {
      const ex = EXAMPLES[currentMode];
      parseJsonCheck.checked = false;
      stateInput.value = ex.state;
      if (currentMode === "noul") {
        questionInput.value = ex.question;
        trueDescInput.value = ex.trueDesc;
        falseDescInput.value = ex.falseDesc;
      } else if (currentMode === "choice") {
        questionInput.value = ex.question;
        optionsInput.value = ex.options;
      } else if (currentMode === "score") {
        questionInput.value = ex.question;
        levelsInput.value = ex.levels;
      } else if (currentMode === "locate") {
        locateQueriesInput.value = ex.queries;
      }
      setError("");
    });

    loadBtn.addEventListener("click", async () => {
      setError("");
      setBusy(true);
      loadBtn.textContent = "Loading...";
      try {
        const data = await apiCall("/api/load", {
          model_dir: modelDirInput.value.trim() || null,
        });
        updateStatusUI(data.status);
      } catch (err) {
        setError(err.message);
      } finally {
        loadBtn.textContent = "Load Model";
        setBusy(false);
      }
    });

    unloadBtn.addEventListener("click", async () => {
      setError("");
      setBusy(true);
      try {
        const data = await apiCall("/api/unload", {});
        updateStatusUI(data.status);
      } catch (err) {
        setError(err.message);
      } finally {
        setBusy(false);
      }
    });

    function createProbRow(label, prob) {
      const pct = (prob * 100).toFixed(1) + "%";
      const item = document.createElement("div");
      item.className = "prob-item";

      const head = document.createElement("div");
      head.className = "prob-head";
      const lbl = document.createElement("span");
      lbl.textContent = label;
      const val = document.createElement("span");
      val.className = "mono";
      val.textContent = pct;
      head.append(lbl, val);

      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.width = Math.max(0, Math.min(100, prob * 100)) + "%";
      track.appendChild(fill);

      item.append(head, track);
      return item;
    }

    function renderHighlightedText(text, spans) {
      const box = document.createElement("div");
      box.className = "highlight-box";
      if (!spans || spans.length === 0) {
        box.textContent = text;
        return box;
      }

      const chars = Array.from(text);
      const sorted = [...spans].sort((a, b) => a.start - b.start || b.end - a.end);
      let cursor = 0;

      for (const sp of sorted) {
        const s = Math.max(cursor, Math.min(chars.length, sp.start));
        const e = Math.max(s, Math.min(chars.length, sp.end));
        if (s > cursor) {
          box.appendChild(document.createTextNode(chars.slice(cursor, s).join("")));
        }
        if (e > s) {
          const mark = document.createElement("mark");
          mark.className = "span-hl";
          mark.title = "Score: " + sp.score.toFixed(3) + " [" + sp.start + ":" + sp.end + "]";
          mark.textContent = chars.slice(s, e).join("");
          box.appendChild(mark);
        }
        cursor = e;
      }
      if (cursor < chars.length) {
        box.appendChild(document.createTextNode(chars.slice(cursor).join("")));
      }
      return box;
    }

    function renderResult(mode, result, stateText) {
      resultContainer.innerHTML = "";
      resultEmpty.classList.add("hidden");
      resultContainer.classList.remove("hidden");

      if (mode === "noul") {
        const summary = document.createElement("div");
        summary.className = "summary";
        const main = document.createElement("div");
        main.className = "summary-main";
        main.textContent = "Answer: " + (result.answer ? "YES (True)" : "NO (False)");
        const sub = document.createElement("div");
        sub.className = "summary-sub";
        sub.textContent = "Confidence: " + (result.confidence * 100).toFixed(1) + "%";
        summary.append(main, sub);

        const list = document.createElement("div");
        list.className = "prob-list";
        list.appendChild(createProbRow("True (Yes)", result.p_true));
        list.appendChild(createProbRow("False (No)", result.p_false));
        resultContainer.append(summary, list);
        return;
      }

      if (mode === "choice") {
        const summary = document.createElement("div");
        summary.className = "summary";
        const main = document.createElement("div");
        main.className = "summary-main";
        main.textContent = "Choice: " + result.choice;
        const sub = document.createElement("div");
        sub.className = "summary-sub";
        sub.textContent = "Confidence: " + (result.confidence * 100).toFixed(1) + "%";
        summary.append(main, sub);

        const list = document.createElement("div");
        list.className = "prob-list";
        const entries = Object.entries(result.probabilities || {}).sort((a, b) => b[1] - a[1]);
        for (const [opt, prob] of entries) {
          list.appendChild(createProbRow(opt, prob));
        }
        resultContainer.append(summary, list);
        return;
      }

      if (mode === "score") {
        const summary = document.createElement("div");
        summary.className = "summary";
        const main = document.createElement("div");
        main.className = "summary-main";
        main.textContent = "Score: " + result.score.toFixed(4) + " (Rounded Level: " + result.rounded_level + ")";
        const sub = document.createElement("div");
        sub.className = "summary-sub";
        sub.textContent = "Confidence: " + (result.confidence * 100).toFixed(1) + "%";
        summary.append(main, sub);

        const list = document.createElement("div");
        list.className = "prob-list";
        const levels = result.levels || [];
        const probs = result.probabilities || [];
        for (let i = 0; i < probs.length; i++) {
          const label = levels[i] ? (i + ": " + levels[i]) : ("Level " + i);
          list.appendChild(createProbRow(label, probs[i]));
        }
        resultContainer.append(summary, list);

        if (result.legend !== null && result.legend !== undefined) {
          const leg = document.createElement("div");
          leg.className = "summary-sub mono";
          leg.textContent = "Legend: " + JSON.stringify(result.legend);
          resultContainer.appendChild(leg);
        }
        return;
      }

      if (mode === "locate") {
        const entries = Object.entries(result.queries || {});
        for (const [queryName, loc] of entries) {
          const block = document.createElement("div");
          block.className = "summary";

          const title = document.createElement("div");
          title.style.fontWeight = "700";
          title.style.marginBottom = "8px";
          title.textContent = queryName + " (" + loc.spans.length + " span" + (loc.spans.length === 1 ? "" : "s") + ")";
          block.appendChild(title);

          block.appendChild(renderHighlightedText(stateText, loc.spans));

          if (loc.spans.length > 0) {
            const table = document.createElement("table");
            table.style.marginTop = "10px";
            const thead = document.createElement("thead");
            thead.innerHTML = "<tr><th>Range</th><th>Score</th><th>Extracted Text</th></tr>";
            const tbody = document.createElement("tbody");
            for (const sp of loc.spans) {
              const tr = document.createElement("tr");
              const tdRange = document.createElement("td");
              tdRange.className = "mono";
              tdRange.textContent = sp.start + ":" + sp.end;
              const tdScore = document.createElement("td");
              tdScore.className = "mono";
              tdScore.textContent = sp.score.toFixed(4);
              const tdText = document.createElement("td");
              tdText.className = "mono";
              tdText.textContent = sp.text;
              tr.append(tdRange, tdScore, tdText);
              tbody.appendChild(tr);
            }
            table.append(thead, tbody);
            block.appendChild(table);
          }

          resultContainer.appendChild(block);
        }
      }
    }

    async function runEvaluation() {
      setError("");
      setBusy(true);
      runBtn.textContent = "Running...";
      elapsedLabel.textContent = "";

      try {
        const payload = {
          mode: currentMode,
          model_dir: modelDirInput.value.trim() || null,
          state: stateInput.value,
          parse_state_json: parseJsonCheck.checked,
          question: questionInput.value.trim() || null,
          temperature: tempInput.value === "" ? null : Number(tempInput.value),
        };

        if (currentMode === "noul") {
          payload.true_description = trueDescInput.value.trim() || null;
          payload.false_description = falseDescInput.value.trim() || null;
        } else if (currentMode === "choice") {
          payload.options_text = optionsInput.value;
        } else if (currentMode === "score") {
          payload.levels_text = levelsInput.value;
        } else if (currentMode === "locate") {
          payload.queries_text = locateQueriesInput.value;
        }

        const data = await apiCall("/api/run", payload);
        updateStatusUI(data.status);
        elapsedLabel.textContent = data.elapsed_ms.toFixed(1) + " ms";
        renderResult(currentMode, data.result, stateInput.value);
      } catch (err) {
        setError(err.message);
      } finally {
        runBtn.textContent = "Run Evaluation";
        setBusy(false);
      }
    }

    runBtn.addEventListener("click", runEvaluation);
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        if (!runBtn.disabled) runEvaluation();
      }
    });

    refreshStatus();
  </script>
</body>
</html>
"""


class DeciderTesterService:
    """Thread-safe wrapper around ``DeciderClient`` for the local test UI."""

    def __init__(self, default_model_dir: Path = DEFAULT_MLX_MODEL_DIR) -> None:
        self._lock = threading.Lock()
        self._default_model_dir = Path(default_model_dir).resolve()
        self._client = DeciderClient(model_dir=self._default_model_dir)

    def _ensure_client(self, model_dir: str | None) -> DeciderClient:
        target = Path(model_dir).expanduser().resolve() if model_dir else self._default_model_dir
        if self._client.runtime.model_dir != target:
            if self._client.is_loaded:
                self._client.unload()
            self._client = DeciderClient(model_dir=target)
        return self._client

    def _status_dict(self) -> dict[str, Any]:
        status = dataclasses.asdict(self._client.status())
        status["default_model_dir"] = str(self._default_model_dir)
        return status

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_dict()

    def load_model(self, model_dir: str | None = None) -> dict[str, Any]:
        with self._lock:
            client = self._ensure_client(model_dir)
            client.load()
            return self._status_dict()

    def unload_model(self) -> dict[str, Any]:
        with self._lock:
            self._client.unload()
            return self._status_dict()

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        mode = str(payload.get("mode", "")).strip()
        model_dir = payload.get("model_dir")
        raw_state = payload.get("state", "")
        parse_state_json = bool(payload.get("parse_state_json", False))
        question = payload.get("question")
        temperature = payload.get("temperature")

        if mode != "locate" and parse_state_json:
            try:
                state: Any = json.loads(raw_state)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in State: {exc}") from exc
        else:
            state = raw_state

        with self._lock:
            client = self._ensure_client(model_dir)
            started = time.perf_counter()

            if mode == "noul":
                res = client.noul(
                    state,
                    question=question,
                    true_description=payload.get("true_description"),
                    false_description=payload.get("false_description"),
                    temperature=temperature,
                )
                result_data: dict[str, Any] = {
                    "answer": res.answer,
                    "p_true": res.p_true,
                    "p_false": res.p_false,
                    "confidence": res.confidence,
                }
            elif mode == "choice":
                options = _parse_choice_options(str(payload.get("options_text", "")))
                res = client.choice(
                    state,
                    options,
                    question=question,
                    temperature=temperature,
                )
                result_data = {
                    "choice": res.choice,
                    "probabilities": res.probabilities,
                    "confidence": res.confidence,
                }
            elif mode == "score":
                levels = _parse_lines(str(payload.get("levels_text", "")))
                res = client.score(
                    state,
                    levels,
                    question=question,
                    temperature=temperature,
                )
                result_data = {
                    "score": res.score,
                    "rounded_level": res.rounded_level,
                    "probabilities": res.probabilities,
                    "levels": levels,
                    "legend": res.legend,
                    "confidence": res.confidence,
                }
            elif mode == "locate":
                queries = _parse_lines(str(payload.get("queries_text", "")))
                if not queries:
                    raise ValueError("Provide at least one locate query.")
                if len(queries) == 1:
                    single_res = client.locate(str(state), queries[0])
                    grouped = {queries[0]: single_res}
                else:
                    grouped = client.locate(str(state), queries)
                result_data = {
                    "queries": {
                        q_name: {
                            "spans": [
                                {
                                    "start": sp.start,
                                    "end": sp.end,
                                    "text": sp.text,
                                    "score": sp.score,
                                }
                                for sp in loc_res.spans
                            ]
                        }
                        for q_name, loc_res in grouped.items()
                    }
                }
            else:
                raise ValueError(f"Unsupported evaluation mode: {mode}")

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return {
                "result": result_data,
                "elapsed_ms": elapsed_ms,
                "status": self._status_dict(),
            }


def _parse_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _parse_choice_options(text: str) -> list[str] | dict[str, str | None]:
    lines = _parse_lines(text)
    if not lines:
        raise ValueError("Provide at least one option for choice evaluation.")

    if any("::" in line for line in lines):
        mapping: dict[str, str | None] = {}
        for line in lines:
            if "::" in line:
                key, desc = line.split("::", 1)
                key_clean = key.strip()
                if not key_clean:
                    raise ValueError(f"Option name cannot be empty in line: '{line}'")
                mapping[key_clean] = desc.strip() or None
            else:
                mapping[line] = None
        return mapping

    return lines


def _make_handler(service: DeciderTesterService) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            length = int(raw_len) if raw_len.isdigit() else 0
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("Request JSON body must be an object.")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/" or self.path.startswith("/?"):
                body = _HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/status":
                self._send_json(HTTPStatus.OK, {"ok": True, "status": service.get_status()})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read_json_body()
                if self.path == "/api/load":
                    status = service.load_model(body.get("model_dir"))
                    self._send_json(HTTPStatus.OK, {"ok": True, "status": status})
                    return

                if self.path == "/api/unload":
                    status = service.unload_model()
                    self._send_json(HTTPStatus.OK, {"ok": True, "status": status})
                    return

                if self.path == "/api/run":
                    data = service.run(body)
                    self._send_json(HTTPStatus.OK, {"ok": True, **data})
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
            except (DeciderError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                )

    return _Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a simple local web UI to test the Decider model.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765, 0 = auto)")
    parser.add_argument(
        "--model-dir",
        default=str(DEFAULT_MLX_MODEL_DIR),
        help="Default MLX model directory",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open the browser automatically",
    )
    args = parser.parse_args()

    service = DeciderTesterService(default_model_dir=Path(args.model_dir))
    handler_cls = _make_handler(service)

    try:
        server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    except OSError:
        server = ThreadingHTTPServer((args.host, 0), handler_cls)

    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}/"
    print(f"Decider Tester UI running at: {url}")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
        service.unload_model()


if __name__ == "__main__":
    main()