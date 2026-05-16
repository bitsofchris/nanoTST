const state = {
  latest: null,
  networkKey: null,
  replayIndex: null,
  replayFollow: true,
};

const els = {
  form: document.querySelector("#config-form"),
  status: document.querySelector("#status"),
  runId: document.querySelector("#run-id"),
  runPath: document.querySelector("#run-path"),
  metricEpoch: document.querySelector("#metric-epoch"),
  metricTrain: document.querySelector("#metric-train"),
  metricVal: document.querySelector("#metric-val"),
  metricBest: document.querySelector("#metric-best"),
  lossChart: document.querySelector("#loss-chart"),
  predictionGrid: document.querySelector("#prediction-grid"),
  replayGrid: document.querySelector("#replay-grid"),
  replaySlider: document.querySelector("#replay-slider"),
  replayLabel: document.querySelector("#replay-label"),
  replayFollow: document.querySelector("#replay-follow"),
  networkTotal: document.querySelector("#network-total"),
  networkFlow: document.querySelector("#network-flow"),
  networkDiagram: document.querySelector("#network-diagram"),
  networkRows: document.querySelector("#network-rows"),
  detailRun: document.querySelector("#detail-run"),
  detailStatus: document.querySelector("#detail-status"),
  detailElapsed: document.querySelector("#detail-elapsed"),
  detailOutput: document.querySelector("#detail-output"),
  error: document.querySelector("#error"),
};

function numericField(form, name) {
  const value = new FormData(form).get(name);
  return Number(value);
}

function payloadFromForm() {
  const data = new FormData(els.form);
  const payload = {
    run_name: String(data.get("run_name") || "").trim() || null,
    train_series: numericField(els.form, "train_series"),
    eval_series: numericField(els.form, "eval_series"),
    epochs: numericField(els.form, "epochs"),
    batch_size: numericField(els.form, "batch_size"),
    lr: numericField(els.form, "lr"),
    d_model: numericField(els.form, "d_model"),
    n_heads: numericField(els.form, "n_heads"),
    n_layers: numericField(els.form, "n_layers"),
    patch_size: numericField(els.form, "patch_size"),
    seed: numericField(els.form, "seed"),
    eval_seed: numericField(els.form, "eval_seed"),
    record_snapshots: Boolean(data.get("record_snapshots")),
  };
  return payload;
}

async function api(path, body = null) {
  const options = body
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : { method: "POST" };
  const res = await fetch(path, options);
  const json = await res.json();
  if (!res.ok) throw new Error(json.error || `request failed: ${res.status}`);
  return json;
}

async function getNetwork(payload) {
  return api("/api/network", payload);
}

async function getState() {
  const res = await fetch("/api/state");
  return res.json();
}

function fmt(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(value)) return "--";
  return Number(value).toFixed(digits);
}

function fmtSeconds(value) {
  if (value === null || value === undefined) return "--";
  if (value < 60) return `${value.toFixed(1)}s`;
  const minutes = Math.floor(value / 60);
  const seconds = Math.round(value % 60);
  return `${minutes}m ${seconds}s`;
}

function updateMetrics(data) {
  const history = data.history || [];
  const last = history[history.length - 1] || {};
  els.status.textContent = data.status || "idle";
  els.runId.textContent = data.run_id || "No run";
  els.runPath.textContent = data.out_dir || "";
  els.metricEpoch.textContent = `${data.current_epoch || 0}${data.config ? ` / ${data.config.epochs}` : ""}`;
  els.metricTrain.textContent = fmt(last.train_loss);
  els.metricVal.textContent = fmt(last.val_loss);
  els.metricBest.textContent = fmt(data.best_val_loss);
  els.detailRun.textContent = data.run_id || "--";
  els.detailStatus.textContent = data.status || "idle";
  els.detailElapsed.textContent = fmtSeconds(data.elapsed_seconds);
  els.detailOutput.textContent = data.out_dir || "--";
  els.error.textContent = data.error || "";
  updateConfigLock(data.status);
}

function updateConfigLock(status) {
  const active = ["created", "running", "paused", "stopping"].includes(status);
  els.form.querySelectorAll("input").forEach((input) => {
    input.disabled = active;
  });
}

function drawChart(canvas, series, opts = {}) {
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, width, height);
  const points = Object.values(series).flat();
  if (!points.length) {
    ctx.fillStyle = "#657080";
    ctx.font = "14px system-ui";
    ctx.fillText("No data", 24, 36);
    return;
  }

  const pad = { left: 52, right: 18, top: 20, bottom: 36 };
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  let xMin = Math.min(...xs), xMax = Math.max(...xs);
  let yMin = Math.min(...ys), yMax = Math.max(...ys);
  if (xMin === xMax) xMax = xMin + 1;
  if (yMin === yMax) yMax = yMin + 1;
  const yPad = (yMax - yMin) * 0.08;
  yMin -= yPad;
  yMax += yPad;

  const sx = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * (width - pad.left - pad.right);
  const sy = (y) => height - pad.bottom - ((y - yMin) / (yMax - yMin)) * (height - pad.top - pad.bottom);

  ctx.strokeStyle = "#d7dde5";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, height - pad.bottom);
  ctx.lineTo(width - pad.right, height - pad.bottom);
  ctx.stroke();

  ctx.fillStyle = "#657080";
  ctx.font = "12px system-ui";
  ctx.fillText(yMax.toFixed(2), 8, pad.top + 5);
  ctx.fillText(yMin.toFixed(2), 8, height - pad.bottom);

  const colors = opts.colors || ["#2563eb", "#b42318", "#0f766e"];
  Object.entries(series).forEach(([name, values], idx) => {
    if (!values.length) return;
    ctx.strokeStyle = colors[idx % colors.length];
    ctx.lineWidth = 2;
    ctx.beginPath();
    values.forEach((point, i) => {
      const x = sx(point.x), y = sy(point.y);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.fillStyle = colors[idx % colors.length];
    ctx.fillText(name, pad.left + idx * 90, height - 10);
  });
}

function drawLoss(history) {
  drawChart(els.lossChart, {
    train: history.map((row) => ({ x: row.epoch, y: row.train_loss })),
    val: history.map((row) => ({ x: row.epoch, y: row.val_loss })),
  });
}

function renderPredictions(predictions) {
  drawPredictionGrid(els.predictionGrid, predictions);
}

function drawPredictionGrid(container, predictions) {
  const names = Object.keys(predictions || {});
  if (!names.length) {
    container.innerHTML = "";
    return;
  }
  container.innerHTML = names.map((name) => `
    <div class="prediction">
      <h2>${name}</h2>
      <canvas data-case="${name}" width="520" height="230"></canvas>
    </div>
  `).join("");
  container.querySelectorAll("canvas").forEach((canvas) => {
    const name = canvas.dataset.case;
    const rows = predictions[name] || [];
    drawChart(canvas, {
      actual: rows.map((row) => ({ x: row.t, y: row.actual })),
      pred: rows.map((row) => ({ x: row.t, y: row.pred })),
    }, { colors: ["#17202a", "#2563eb"] });
  });
}

function renderReplay(snapshots) {
  const count = snapshots.length;
  els.replaySlider.max = String(Math.max(count - 1, 0));
  els.replaySlider.disabled = count === 0;
  els.replayFollow.disabled = count === 0;

  if (count === 0) {
    els.replayLabel.textContent = "No snapshots";
    els.replayGrid.innerHTML = "";
    state.replayIndex = null;
    return;
  }

  if (state.replayFollow || state.replayIndex === null || state.replayIndex >= count) {
    state.replayIndex = count - 1;
  }

  els.replaySlider.value = String(state.replayIndex);
  const snapshot = snapshots[state.replayIndex];
  els.replayLabel.textContent = `Epoch ${snapshot.epoch} | train ${fmt(snapshot.train_loss)} | val ${fmt(snapshot.val_loss)}`;
  drawPredictionGrid(els.replayGrid, snapshot.predictions || {});
}

function formatInt(value) {
  return Number(value || 0).toLocaleString();
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function activeConfig(data) {
  return data && data.config ? data.config : payloadFromForm();
}

async function renderNetwork(config) {
  const key = JSON.stringify(config);
  if (state.networkKey === key) return;
  state.networkKey = key;
  try {
    const network = await getNetwork(config);
    els.networkTotal.textContent = `${formatInt(network.total_params)} params`;
    els.networkFlow.innerHTML = renderFlow(network.flow || []);
    els.networkDiagram.innerHTML = network.modules.map((module) => `
      <div class="network-node">
        <strong>${escapeHtml(module.label)}</strong>
        <span>${escapeHtml(module.shape)}</span>
        <em>${formatInt(module.params)}</em>
      </div>
    `).join("");
    els.networkRows.innerHTML = network.modules.map((module) => `
      <tr>
        <td>${escapeHtml(module.label)}</td>
        <td><code>${escapeHtml(module.path)}</code></td>
        <td>${escapeHtml(module.shape)}</td>
        <td>${formatInt(module.params)}</td>
      </tr>
    `).join("");
  } catch (err) {
    state.networkKey = null;
    els.networkTotal.textContent = "-- params";
    els.networkFlow.innerHTML = "";
    els.networkDiagram.innerHTML = "";
    els.networkRows.innerHTML = "";
    els.error.textContent = err.message;
  }
}

function renderFlow(flow) {
  return flow.map((node) => `
    <div class="flow-step ${node.children ? "flow-step-wide" : ""}">
      <div class="flow-card">
        <strong>${escapeHtml(node.label)}</strong>
        <code>${escapeHtml(node.shape)}</code>
        <span>${escapeHtml(node.detail)}</span>
      </div>
      ${node.children ? `<div class="flow-children">${node.children.map((child) => `
        <div class="flow-child">
          <strong>${escapeHtml(child.label)}</strong>
          <code>${escapeHtml(child.shape)}</code>
          <span>${escapeHtml(child.detail)}</span>
        </div>
      `).join("")}</div>` : ""}
    </div>
  `).join("");
}

function render(data) {
  state.latest = data;
  updateMetrics(data);
  drawLoss(data.history || []);
  renderPredictions(data.predictions || {});
  renderReplay(data.snapshots || []);
  renderNetwork(activeConfig(data));
}

async function refresh() {
  try {
    render(await getState());
  } catch (err) {
    els.error.textContent = err.message;
  }
}

document.querySelector("#start").addEventListener("click", async () => {
  try {
    render(await api("/api/start", payloadFromForm()));
  } catch (err) {
    els.error.textContent = err.message;
  }
});

document.querySelector("#pause").addEventListener("click", async () => render(await api("/api/pause")));
document.querySelector("#resume").addEventListener("click", async () => render(await api("/api/resume")));
document.querySelector("#stop").addEventListener("click", async () => render(await api("/api/stop")));
document.querySelector("#save").addEventListener("click", async () => render(await api("/api/save")));

els.replaySlider.addEventListener("input", () => {
  state.replayFollow = false;
  state.replayIndex = Number(els.replaySlider.value);
  renderReplay(state.latest?.snapshots || []);
});

els.replayFollow.addEventListener("click", () => {
  state.replayFollow = true;
  renderReplay(state.latest?.snapshots || []);
});

document.querySelectorAll(".tabs button").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach((item) => item.classList.remove("active"));
    document.querySelectorAll(".tab").forEach((item) => item.classList.remove("active"));
    button.classList.add("active");
    document.querySelector(`#${button.dataset.tab}`).classList.add("active");
  });
});

els.form.addEventListener("input", () => {
  if (els.form.querySelector("input:disabled")) return;
  state.networkKey = null;
  renderNetwork(payloadFromForm());
});

refresh();
setInterval(refresh, 800);
