const state = {
  latest: null,
  networkKey: null,
  dataPreviewKey: null,
  replayIndex: null,
  replayFollow: true,
  predictionMode: "original",
  runsLoaded: false,
};

const els = {
  form: document.querySelector("#config-form"),
  dataPreset: document.querySelector("#data-preset"),
  mixRatios: document.querySelector("#mix-ratios"),
  trainingScheduleSummary: document.querySelector("#training-schedule-summary"),
  status: document.querySelector("#status"),
  runId: document.querySelector("#run-id"),
  runPath: document.querySelector("#run-path"),
  metricEpoch: document.querySelector("#metric-epoch"),
  metricTrain: document.querySelector("#metric-train"),
  metricVal: document.querySelector("#metric-val"),
  metricBest: document.querySelector("#metric-best"),
  startButton: document.querySelector("#start"),
  familyMetricEpoch: document.querySelector("#family-metric-epoch"),
  familyMetricRows: document.querySelector("#family-metric-rows"),
  familyLossChart: document.querySelector("#family-loss-chart"),
  baselineChart: document.querySelector("#baseline-chart"),
  baselineRows: document.querySelector("#baseline-rows"),
  dataPreviewStatus: document.querySelector("#data-preview-status"),
  dataPreviewGrid: document.querySelector("#data-preview-grid"),
  dataSeriesSummary: document.querySelector("#data-series-summary"),
  dataMixSummary: document.querySelector("#data-mix-summary"),
  dataRangeRows: document.querySelector("#data-range-rows"),
  savedDataConfigs: document.querySelector("#saved-data-configs"),
  lossChart: document.querySelector("#loss-chart"),
  predictionGrid: document.querySelector("#prediction-grid"),
  predictionMode: document.querySelector("#prediction-mode"),
  replayGrid: document.querySelector("#replay-grid"),
  replaySlider: document.querySelector("#replay-slider"),
  replayLabel: document.querySelector("#replay-label"),
  replayFollow: document.querySelector("#replay-follow"),
  networkTotal: document.querySelector("#network-total"),
  networkOverview: document.querySelector("#network-overview"),
  networkFlow: document.querySelector("#network-flow"),
  networkDiagram: document.querySelector("#network-diagram"),
  networkRows: document.querySelector("#network-rows"),
  attentionStatus: document.querySelector("#attention-status"),
  attentionCase: document.querySelector("#attention-case"),
  attentionLayer: document.querySelector("#attention-layer"),
  attentionHead: document.querySelector("#attention-head"),
  attentionHeatmap: document.querySelector("#attention-heatmap"),
  probeStatus: document.querySelector("#probe-status"),
  probeFactor: document.querySelector("#probe-factor"),
  probeSummary: document.querySelector("#probe-summary"),
  probeChart: document.querySelector("#probe-chart"),
  probeRows: document.querySelector("#probe-rows"),
  featureStatus: document.querySelector("#feature-status"),
  featureLayer: document.querySelector("#feature-layer"),
  featureFactor: document.querySelector("#feature-factor"),
  featureSelect: document.querySelector("#feature-select"),
  featureHistogram: document.querySelector("#feature-histogram"),
  featureCorrelations: document.querySelector("#feature-correlations"),
  featureExamples: document.querySelector("#feature-examples"),
  interventionStatus: document.querySelector("#intervention-status"),
  interventionCase: document.querySelector("#intervention-case"),
  interventionTarget: document.querySelector("#intervention-target"),
  interventionScale: document.querySelector("#intervention-scale"),
  interventionScaleLabel: document.querySelector("#intervention-scale-label"),
  interventionDelta: document.querySelector("#intervention-delta"),
  interventionChart: document.querySelector("#intervention-chart"),
  runsRows: document.querySelector("#runs-rows"),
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
    series_length: numericField(els.form, "series_length"),
    patch_size: numericField(els.form, "patch_size"),
    seed: numericField(els.form, "seed"),
    eval_seed: numericField(els.form, "eval_seed"),
    flat_weight: numericField(els.form, "flat_weight"),
    trend_weight: numericField(els.form, "trend_weight"),
    sine_weight: numericField(els.form, "sine_weight"),
    noisy_sine_weight: numericField(els.form, "noisy_sine_weight"),
    jump_weight: numericField(els.form, "jump_weight"),
    freq_min: numericField(els.form, "freq_min"),
    freq_max: numericField(els.form, "freq_max"),
    amplitude_min: numericField(els.form, "amplitude_min"),
    amplitude_max: numericField(els.form, "amplitude_max"),
    trend_min: numericField(els.form, "trend_min"),
    trend_max: numericField(els.form, "trend_max"),
    offset_min: numericField(els.form, "offset_min"),
    offset_max: numericField(els.form, "offset_max"),
    noise_min: numericField(els.form, "noise_min"),
    noise_max: numericField(els.form, "noise_max"),
    jump_prob: numericField(els.form, "jump_prob"),
    jump_size_min: numericField(els.form, "jump_size_min"),
    jump_size_max: numericField(els.form, "jump_size_max"),
    record_snapshots: Boolean(data.get("record_snapshots")),
  };
  return payload;
}

const DATA_PRESETS = {
  flat_only: {
    flat_weight: 1,
    trend_weight: 0,
    sine_weight: 0,
    noisy_sine_weight: 0,
    jump_weight: 0,
  },
  trend_only: {
    flat_weight: 0,
    trend_weight: 1,
    sine_weight: 0,
    noisy_sine_weight: 0,
    jump_weight: 0,
    trend_min: -0.2,
    trend_max: 0.2,
  },
  sine_only: {
    flat_weight: 0,
    trend_weight: 0,
    sine_weight: 1,
    noisy_sine_weight: 0,
    jump_weight: 0,
    freq_min: 4,
    freq_max: 8,
  },
  noisy_sine_only: {
    flat_weight: 0,
    trend_weight: 0,
    sine_weight: 0,
    noisy_sine_weight: 1,
    jump_weight: 0,
    freq_min: 4,
    freq_max: 8,
    noise_min: 0.08,
    noise_max: 0.25,
  },
  jump_only: {
    flat_weight: 0,
    trend_weight: 0,
    sine_weight: 0,
    noisy_sine_weight: 0,
    jump_weight: 1,
    jump_prob: 1,
  },
  mixed: {
    flat_weight: 1,
    trend_weight: 1,
    sine_weight: 1,
    noisy_sine_weight: 1,
    jump_weight: 1,
    freq_min: 2,
    freq_max: 20,
    noise_min: 0.02,
    noise_max: 0.2,
    jump_prob: 1,
  },
  high_frequency: {
    flat_weight: 0,
    trend_weight: 0,
    sine_weight: 1,
    noisy_sine_weight: 1,
    jump_weight: 0,
    freq_min: 14,
    freq_max: 24,
    patch_size: 16,
  },
};

function applyDataPreset(name) {
  const preset = DATA_PRESETS[name];
  if (!preset) return;
  Object.entries(preset).forEach(([field, value]) => {
    const input = els.form.elements[field];
    if (input) input.value = String(value);
  });
  state.networkKey = null;
  state.dataPreviewKey = null;
  const config = payloadFromForm();
  renderNetwork(config);
  renderDataPreview(config);
  renderDataWorkspace(config);
  renderTrainingSchedule(config);
}

function renderTrainingSchedule(config = payloadFromForm()) {
  const trainSeries = Math.max(0, Number(config.train_series || 0));
  const batchSize = Math.max(1, Number(config.batch_size || 1));
  const epochs = Math.max(0, Number(config.epochs || 0));
  const stepsPerEpoch = trainSeries > 0 ? Math.ceil(trainSeries / batchSize) : 0;
  const totalSteps = stepsPerEpoch * epochs;
  els.trainingScheduleSummary.innerHTML = `
    <div><strong>${fmtMaybeInt(stepsPerEpoch)}</strong><span>steps / epoch</span></div>
    <div><strong>${fmtMaybeInt(totalSteps)}</strong><span>total optimizer steps</span></div>
    <p>1 epoch = one pass through ${fmtMaybeInt(trainSeries)} generated training series. Each step trains on up to ${fmtMaybeInt(batchSize)} series.</p>
  `;
}

function renderMixRatios(config = payloadFromForm()) {
  const html = mixRatioHtml(config);
  els.mixRatios.innerHTML = html;
  if (els.dataMixSummary) els.dataMixSummary.innerHTML = html;
}

function mixRatioHtml(config) {
  const rows = [
    ["Flat", Number(config.flat_weight || 0)],
    ["Trend", Number(config.trend_weight || 0)],
    ["Sine", Number(config.sine_weight || 0)],
    ["Noisy sine", Number(config.noisy_sine_weight || 0)],
    ["Jump", Number(config.jump_weight || 0)],
  ];
  const total = rows.reduce((sum, _row) => sum + Math.max(0, _row[1]), 0);
  return rows.map(([label, value]) => {
    const pct = total > 0 ? (Math.max(0, value) / total) * 100 : 0;
    return `
      <div class="mix-ratio">
        <span>${escapeHtml(label)}</span>
        <strong>${pct.toFixed(0)}%</strong>
        <div><i style="width: ${pct.toFixed(1)}%"></i></div>
      </div>
    `;
  }).join("");
}

function dataConfigFromPayload(config = payloadFromForm()) {
  const keys = [
    "train_series",
    "eval_series",
    "series_length",
    "flat_weight",
    "trend_weight",
    "sine_weight",
    "noisy_sine_weight",
    "jump_weight",
    "freq_min",
    "freq_max",
    "amplitude_min",
    "amplitude_max",
    "trend_min",
    "trend_max",
    "offset_min",
    "offset_max",
    "noise_min",
    "noise_max",
    "jump_prob",
    "jump_size_min",
    "jump_size_max",
  ];
  return Object.fromEntries(keys.map((key) => [key, config[key]]));
}

function renderDataWorkspace(config = payloadFromForm()) {
  els.dataSeriesSummary.textContent = `${fmtMaybeInt(config.train_series)} train | ${fmtMaybeInt(config.eval_series)} eval`;
  renderMixRatios(config);
  const ranges = [
    ["Frequency", config.freq_min, config.freq_max],
    ["Amplitude", config.amplitude_min, config.amplitude_max],
    ["Trend", config.trend_min, config.trend_max],
    ["Offset", config.offset_min, config.offset_max],
    ["Noise", config.noise_min, config.noise_max],
    ["Jump size", config.jump_size_min, config.jump_size_max],
    ["Jump probability", config.jump_prob, null],
  ];
  els.dataRangeRows.innerHTML = ranges.map(([label, min, max]) => `
    <tr>
      <th>${escapeHtml(label)}</th>
      <td>${max === null ? fmt(min, 2) : `${fmt(min, 2)} to ${fmt(max, 2)}`}</td>
    </tr>
  `).join("");
  renderSavedDataConfigs();
}

function savedDataConfigs() {
  try {
    return JSON.parse(localStorage.getItem("nanotst.dataConfigs") || "[]");
  } catch (_err) {
    return [];
  }
}

function saveDataConfig() {
  const config = dataConfigFromPayload();
  const nameBase = els.dataPreset.value !== "custom" ? els.dataPreset.value : (payloadFromForm().run_name || "custom");
  const entry = {
    id: String(Date.now()),
    name: `${nameBase} data`,
    saved_at: new Date().toLocaleString(),
    config,
  };
  const rows = [entry, ...savedDataConfigs()].slice(0, 12);
  localStorage.setItem("nanotst.dataConfigs", JSON.stringify(rows));
  renderSavedDataConfigs();
}

function applySavedDataConfig(id) {
  const entry = savedDataConfigs().find((row) => row.id === id);
  if (!entry) return;
  Object.entries(entry.config).forEach(([field, value]) => {
    const input = els.form.elements[field];
    if (input) input.value = String(value);
  });
  els.dataPreset.value = "custom";
  handleFormConfigChange();
}

function clearSavedDataConfigs() {
  localStorage.removeItem("nanotst.dataConfigs");
  renderSavedDataConfigs();
}

function renderSavedDataConfigs() {
  const rows = savedDataConfigs();
  if (!rows.length) {
    els.savedDataConfigs.innerHTML = `<span class="empty-note">No saved data configs yet.</span>`;
    return;
  }
  els.savedDataConfigs.innerHTML = rows.map((entry) => `
    <div class="saved-config">
      <div>
        <strong>${escapeHtml(entry.name)}</strong>
        <span>${escapeHtml(entry.saved_at)}</span>
      </div>
      <button type="button" data-apply-config="${escapeHtml(entry.id)}">Apply</button>
    </div>
  `).join("");
  els.savedDataConfigs.querySelectorAll("[data-apply-config]").forEach((button) => {
    button.addEventListener("click", () => applySavedDataConfig(button.dataset.applyConfig));
  });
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

async function getDataPreview(payload) {
  return api("/api/data-preview", payload);
}

async function getAttention(payload) {
  return api("/api/attention", payload);
}

async function getProbes(payload) {
  return api("/api/probes", payload);
}

async function getFeatures(payload) {
  return api("/api/features", payload);
}

async function getIntervention(payload) {
  return api("/api/intervention", payload);
}

async function getState() {
  const res = await fetch("/api/state");
  return res.json();
}

async function getRuns() {
  const res = await fetch("/api/runs");
  const json = await res.json();
  if (!res.ok) throw new Error(json.error || `request failed: ${res.status}`);
  return json;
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

function fmtMaybeInt(value) {
  if (value === null || value === undefined) return "--";
  return String(value);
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
  els.startButton.textContent = data.status === "paused" ? "Resume" : data.status === "running" ? "Running" : "Start";
  els.startButton.disabled = ["created", "running", "stopping"].includes(data.status);
  updateConfigLock(data.status);
}

function updateConfigLock(status) {
  const active = ["created", "running", "paused", "stopping"].includes(status);
  els.form.querySelectorAll("input, select").forEach((control) => {
    control.disabled = active;
  });
}

function drawChart(canvas, series, opts = {}) {
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, width, height);
  const points = Object.values(series).flat().filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y));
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
  if (opts.yDomain) {
    yMin = opts.yDomain[0];
    yMax = opts.yDomain[1];
  }
  if (xMin === xMax) xMax = xMin + 1;
  if (yMin === yMax) yMax = yMin + 1;
  if (!opts.yDomain) {
    const yPad = (yMax - yMin) * 0.08;
    yMin -= yPad;
    yMax += yPad;
  }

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
    values = values.filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y));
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

function drawBarChart(canvas, rows, opts = {}) {
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, width, height);
  if (!rows.length) {
    ctx.fillStyle = "#657080";
    ctx.font = "14px system-ui";
    ctx.fillText("No probe data", 24, 36);
    return;
  }
  const pad = { left: 54, right: 20, top: 24, bottom: 62 };
  const values = rows.map((row) => Number(row.value));
  let minValue = Math.min(0, ...values);
  let maxValue = Math.max(1, ...values);
  if (minValue === maxValue) maxValue = minValue + 1;
  const barGap = 10;
  const barWidth = (width - pad.left - pad.right - barGap * (rows.length - 1)) / rows.length;
  const sy = (value) => height - pad.bottom - ((value - minValue) / (maxValue - minValue)) * (height - pad.top - pad.bottom);
  const zeroY = sy(0);
  ctx.strokeStyle = "#d7dde5";
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, height - pad.bottom);
  ctx.lineTo(width - pad.right, height - pad.bottom);
  ctx.stroke();
  ctx.fillStyle = "#657080";
  ctx.font = "12px system-ui";
  ctx.fillText(opts.yLabel || "score", 8, pad.top);
  rows.forEach((row, idx) => {
    const x = pad.left + idx * (barWidth + barGap);
    const y = sy(row.value);
    ctx.fillStyle = row.value >= 0 ? "#0f766e" : "#b42318";
    ctx.fillRect(x, Math.min(y, zeroY), barWidth, Math.max(2, Math.abs(zeroY - y)));
    ctx.fillStyle = "#17202a";
    ctx.save();
    ctx.translate(x + barWidth / 2 - 4, height - 12);
    ctx.rotate(-Math.PI / 4);
    ctx.fillText(row.label, 0, 0);
    ctx.restore();
  });
}

function drawHistogram(canvas, bins) {
  const rows = (bins || []).map((bin) => ({
    label: `${fmt(bin.x0, 2)}`,
    value: bin.count,
  }));
  drawBarChart(canvas, rows, { yLabel: "count" });
}

function drawFeatureExamples(examples) {
  if (!examples.length) {
    els.featureExamples.innerHTML = "";
    return;
  }
  els.featureExamples.innerHTML = examples.map((example, idx) => `
    <div class="feature-example">
      <div class="feature-example-head">
        <strong>${escapeHtml(example.kind)} ${example.rank} | ${escapeHtml(example.family)}</strong>
        <span>act ${fmt(example.activation)}</span>
      </div>
      <canvas data-example="${idx}" width="360" height="160"></canvas>
      <div class="feature-labels">
        freq ${fmt(example.labels.freq, 2)} | amp ${fmt(example.labels.amplitude, 2)} | noise ${fmt(example.labels.noise_std, 2)} | jump ${fmt(example.labels.jump_size, 2)}
      </div>
    </div>
  `).join("");
  els.featureExamples.querySelectorAll("canvas").forEach((canvas) => {
    const example = examples[Number(canvas.dataset.example)];
    drawChart(canvas, {
      value: (example.points || []).map((row) => ({ x: row.t, y: row.value })),
    }, { colors: ["#0f766e"] });
  });
}

function factorLabel(value) {
  return {
    family_id: "Family",
    freq: "Frequency",
    amplitude: "Amplitude",
    trend: "Trend",
    offset: "Offset",
    noise_std: "Noise",
    has_jump: "Has jump",
    jump_pos: "Jump position",
    jump_size: "Jump size",
  }[value] || value;
}

function layerLabel(value) {
  return String(value)
    .replace("blocks.", "B")
    .replace(".resid", " resid")
    .replace(".attn_out", " attn")
    .replace(".ffn_out", " ffn")
    .replace("final_norm", "final")
    .replace("embed", "embed");
}

function targetLabel(value) {
  return String(value)
    .replace("blocks.", "Block ")
    .replace(".attn", " attention")
    .replace(".ffn", " FFN")
    .replace("final_norm", "Final norm");
}

function drawLoss(history) {
  drawChart(els.lossChart, {
    train: history.map((row) => ({ x: row.epoch, y: row.train_loss })),
    val: history.map((row) => ({ x: row.epoch, y: row.val_loss })),
  });
}

function renderFamilyMetrics(history) {
  const last = history[history.length - 1] || null;
  const previous = history.length > 1 ? history[history.length - 2] : null;
  const values = last?.val_by_family || {};
  const previousValues = previous?.val_by_family || {};
  els.familyMetricEpoch.textContent = last ? `Epoch ${last.epoch}` : "--";
  const familyNames = ["flat", "trend", "sine", "noisy_sine", "jump"];
  drawChart(els.familyLossChart, familySeries(history, familyNames), {
    colors: ["#0f766e", "#2563eb", "#7c3aed", "#b45309", "#b42318"],
  });
  els.familyMetricRows.innerHTML = familyNames.map((family) => `
    <tr>
      <td>${escapeHtml(family)}</td>
      <td>${fmt(values[family])}</td>
      <td>${fmtDelta(values[family], previousValues[family])}</td>
    </tr>
  `).join("");
}

function renderBaselines(history) {
  const last = history[history.length - 1] || null;
  const previous = history.length > 1 ? history[history.length - 2] : null;
  const values = last?.val_baselines || {};
  const previousValues = previous?.val_baselines || {};
  const chartNames = [
    ["mase", "MASE"],
    ["seasonal_mase", "seasonal MASE"],
  ];
  drawChart(els.baselineChart, baselineSeries(history, chartNames), {
    colors: ["#2563eb", "#b42318"],
  });
  const tableNames = [
    ["model_mae", "model MAE"],
    ["naive_mae", "naive MAE"],
    ["seasonal_naive_mae", "seasonal naive MAE"],
    ["mase", "MASE"],
    ["seasonal_mase", "seasonal MASE"],
  ];
  els.baselineRows.innerHTML = tableNames.map(([key, label]) => `
    <tr>
      <td>${escapeHtml(label)}</td>
      <td>${fmt(values[key])}</td>
      <td>${fmtDelta(values[key], previousValues[key])}</td>
    </tr>
  `).join("");
}

function baselineSeries(history, names) {
  const series = {};
  names.forEach(([key, label]) => {
    series[label] = history
      .filter((row) => row.val_baselines && row.val_baselines[key] !== null && row.val_baselines[key] !== undefined)
      .map((row) => ({ x: row.epoch, y: row.val_baselines[key] }));
  });
  return series;
}

function familySeries(history, familyNames) {
  const series = {};
  familyNames.forEach((family) => {
    series[family] = history
      .filter((row) => row.val_by_family && row.val_by_family[family] !== null && row.val_by_family[family] !== undefined)
      .map((row) => ({ x: row.epoch, y: row.val_by_family[family] }));
  });
  return series;
}

function fmtDelta(value, previous) {
  if (value === null || value === undefined || previous === null || previous === undefined) return "--";
  const delta = Number(value) - Number(previous);
  const sign = delta > 0 ? "+" : "";
  return `${sign}${delta.toFixed(4)}`;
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
      <div class="prediction-stats" data-stats="${name}"></div>
    </div>
  `).join("");
  container.querySelectorAll("canvas").forEach((canvas) => {
    const name = canvas.dataset.case;
    const rows = predictions[name] || [];
    const fields = predictionFields();
    drawChart(canvas, {
      actual: rows.map((row) => ({ x: row.t, y: predictionValue(row, fields.actual) })),
      pred: rows.map((row) => ({ x: row.t, y: predictionValue(row, fields.pred) })),
    }, {
      colors: ["#17202a", "#2563eb"],
      yDomain: predictionYDomain(rows, fields),
    });
    const stats = container.querySelector(`[data-stats="${CSS.escape(name)}"]`);
    if (stats) stats.innerHTML = predictionStats(rows, fields);
  });
}

function predictionFields() {
  if (state.predictionMode === "original") {
    return { actual: "actual_original", pred: "pred_original" };
  }
  return { actual: "actual", pred: "pred" };
}

function predictionValue(row, field) {
  if (row[field] !== null && row[field] !== undefined) return row[field];
  if (field === "actual_original") return row.actual;
  if (field === "pred_original") return row.pred;
  return row[field];
}

function predictionYDomain(rows, fields) {
  const values = rows
    .flatMap((row) => [predictionValue(row, fields.actual), predictionValue(row, fields.pred)])
    .filter((value) => Number.isFinite(value));
  if (!values.length) return null;
  let yMin = Math.min(...values);
  let yMax = Math.max(...values);
  const minRange = state.predictionMode === "normalized" ? 0.5 : 0.25;
  if (yMax - yMin < minRange) {
    const center = state.predictionMode === "normalized" ? 0 : (yMin + yMax) / 2;
    yMin = center - minRange / 2;
    yMax = center + minRange / 2;
  } else {
    const pad = (yMax - yMin) * 0.08;
    yMin -= pad;
    yMax += pad;
  }
  return [yMin, yMax];
}

function predictionStats(rows, fields) {
  const errors = rows
    .map((row) => Number(predictionValue(row, fields.pred)) - Number(predictionValue(row, fields.actual)))
    .filter((value) => Number.isFinite(value));
  if (!errors.length) return "";
  const mae = errors.reduce((sum, value) => sum + Math.abs(value), 0) / errors.length;
  const mse = errors.reduce((sum, value) => sum + value * value, 0) / errors.length;
  const sigmaValues = rows.map((row) => Number(row.sigma)).filter((value) => Number.isFinite(value));
  const sigma = sigmaValues.length
    ? sigmaValues.reduce((sum, value) => sum + value, 0) / sigmaValues.length
    : null;
  const unit = state.predictionMode === "normalized" ? "norm" : "orig";
  return `
    <span>${unit} MAE ${fmt(mae, 4)}</span>
    <span>${unit} MSE ${fmt(mse, 4)}</span>
    <span>sigma ${fmt(sigma, 4)}</span>
  `;
}

function drawDataPreviewGrid(container, previews) {
  const names = Object.keys(previews || {});
  if (!names.length) {
    container.innerHTML = "";
    return;
  }
  container.innerHTML = names.map((name) => `
    <div class="prediction">
      <h2>${name}</h2>
      <canvas data-family="${name}" width="520" height="230"></canvas>
    </div>
  `).join("");
  container.querySelectorAll("canvas").forEach((canvas) => {
    const name = canvas.dataset.family;
    const rows = previews[name] || [];
    drawChart(canvas, {
      sample: rows.map((row) => ({ x: row.t, y: row.value })),
    }, { colors: ["#0f766e"] });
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
  const label = snapshot.label || `Epoch ${snapshot.epoch}`;
  els.replayLabel.textContent = `${label} | train ${fmt(snapshot.train_loss)} | val ${fmt(snapshot.val_loss)}`;
  drawPredictionGrid(els.replayGrid, snapshot.predictions || {});
}

async function renderRuns() {
  try {
    const payload = await getRuns();
    const runs = payload.runs || [];
    state.runsLoaded = true;
    if (!runs.length) {
      els.runsRows.innerHTML = `<tr><td colspan="13">No saved web runs yet.</td></tr>`;
      return;
    }
    els.runsRows.innerHTML = runs.map((run) => {
      const losses = run.family_losses || {};
      return `
        <tr>
          <td><strong>${escapeHtml(run.run_id)}</strong><span>${escapeHtml(run.updated_at || "")}</span></td>
          <td>${fmtMaybeInt(run.epochs)} / ${fmtMaybeInt(run.target_epochs)}</td>
          <td>d${fmtMaybeInt(run.d_model)} h${fmtMaybeInt(run.n_heads)} l${fmtMaybeInt(run.n_layers)} len${fmtMaybeInt(run.series_length)} p${fmtMaybeInt(run.patch_size)}</td>
          <td>${fmt(run.final_val_loss)}</td>
          <td>${fmt(run.best_val_loss)}</td>
          <td>${fmt(run.final_mase)}</td>
          <td>${fmt(run.final_seasonal_mase)}</td>
          <td>${fmt(losses.flat)}</td>
          <td>${fmt(losses.trend)}</td>
          <td>${fmt(losses.sine)}</td>
          <td>${fmt(losses.noisy_sine)}</td>
          <td>${fmt(losses.jump)}</td>
          <td>${fmtSeconds(run.elapsed_seconds)}</td>
        </tr>
      `;
    }).join("");
  } catch (err) {
    els.error.textContent = err.message;
  }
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
  const active = data && ["created", "running", "paused", "stopping"].includes(data.status);
  return active && data.config ? data.config : payloadFromForm();
}

async function renderNetwork(config) {
  const key = JSON.stringify(config);
  if (state.networkKey === key) return;
  state.networkKey = key;
  try {
    const network = await getNetwork(config);
    els.networkTotal.textContent = `${formatInt(network.total_params)} params`;
    els.networkOverview.innerHTML = renderNetworkOverview(network);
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
    els.networkOverview.innerHTML = "";
    els.networkFlow.innerHTML = "";
    els.networkDiagram.innerHTML = "";
    els.networkRows.innerHTML = "";
    els.error.textContent = err.message;
  }
}

function renderNetworkOverview(network) {
  const config = network.config || {};
  const cards = [
    ["Input series", `${config.series_length} points`, "one generated time series"],
    ["Patch tokens", `${network.n_patches} tokens`, `${config.patch_size} points per token`],
    ["Embedding width", `d_model ${config.d_model}`, "features per patch token"],
    ["Transformer", `${config.n_layers} layers`, `${config.n_heads} attention heads per layer`],
    ["Output head", "mu + sigma", `predicts next ${config.patch_size}-point patch`],
  ];
  return cards.map(([label, value, detail], idx) => `
    <div class="network-overview-card">
      <span>${idx + 1}</span>
      <strong>${escapeHtml(label)}</strong>
      <em>${escapeHtml(value)}</em>
      <small>${escapeHtml(detail)}</small>
    </div>
  `).join("");
}

async function renderDataPreview(config) {
  const key = JSON.stringify(config);
  if (state.dataPreviewKey === key) return;
  state.dataPreviewKey = key;
  els.dataPreviewStatus.textContent = "Updating";
  try {
    const preview = await getDataPreview(config);
    drawDataPreviewGrid(els.dataPreviewGrid, preview.families || {});
    els.dataPreviewStatus.textContent = "Current controls";
  } catch (err) {
    state.dataPreviewKey = null;
    els.dataPreviewStatus.textContent = "Preview error";
    els.dataPreviewGrid.innerHTML = "";
    els.error.textContent = err.message;
  }
}

function renderInterpretControls(config) {
  const cases = ["flat", "trend", "sine", "noisy_sine", "jump"];
  syncSelect(els.attentionCase, cases.map((value) => [value, value]));
  syncSelect(els.interventionCase, cases.map((value) => [value, value]));
  syncSelect(
    els.attentionLayer,
    Array.from({ length: Number(config.n_layers || 1) }, (_item, idx) => [String(idx), `Layer ${idx}`])
  );
  syncSelect(
    els.attentionHead,
    Array.from({ length: Number(config.n_heads || 1) }, (_item, idx) => [String(idx), `Head ${idx}`])
  );
  const probeFactors = [
    ["family_id", "Family"],
    ["freq", "Frequency"],
    ["amplitude", "Amplitude"],
    ["trend", "Trend"],
    ["offset", "Offset"],
    ["noise_std", "Noise"],
    ["has_jump", "Has jump"],
    ["jump_size", "Jump size"],
  ];
  syncSelect(els.probeFactor, probeFactors);
  syncSelect(els.featureFactor, probeFactors);
  const layers = [["embed", "Embed"]];
  for (let idx = 0; idx < Number(config.n_layers || 1); idx += 1) {
    layers.push([`blocks.${idx}.resid`, `Block ${idx} resid`]);
    layers.push([`blocks.${idx}.attn_out`, `Block ${idx} attention out`]);
    layers.push([`blocks.${idx}.ffn_out`, `Block ${idx} FFN out`]);
  }
  layers.push(["final_norm", "Final norm"]);
  syncSelect(els.featureLayer, layers);
  const targets = [];
  for (let idx = 0; idx < Number(config.n_layers || 1); idx += 1) {
    targets.push([`blocks.${idx}.attn`, `Block ${idx} attention`]);
    targets.push([`blocks.${idx}.ffn`, `Block ${idx} FFN`]);
  }
  targets.push(["final_norm", "Final norm"]);
  syncSelect(els.interventionTarget, targets);
}

function syncSelect(select, options) {
  const current = select.value;
  select.innerHTML = options.map(([value, label]) => `<option value="${escapeHtml(value)}">${escapeHtml(label)}</option>`).join("");
  if (options.some(([value]) => value === current)) select.value = current;
}

async function loadAttention() {
  try {
    els.attentionStatus.textContent = "Loading";
    const heatmap = await getAttention({
      case: els.attentionCase.value || "sine",
      layer: Number(els.attentionLayer.value || 0),
      head: Number(els.attentionHead.value || 0),
    });
    drawHeatmap(els.attentionHeatmap, heatmap.matrix || [], heatmap.patch_size || 32);
    els.attentionStatus.textContent = `${heatmap.case} | layer ${heatmap.layer} | head ${heatmap.head}`;
  } catch (err) {
    els.attentionStatus.textContent = "Unavailable";
    els.error.textContent = err.message;
    drawHeatmap(els.attentionHeatmap, [], 32);
  }
}

async function loadProbes() {
  try {
    els.probeStatus.textContent = "Running";
    const payload = await getProbes({
      factor: els.probeFactor.value || "family_id",
      summary: els.probeSummary.value || "last",
    });
    const rows = payload.selected_rows || [];
    drawBarChart(els.probeChart, rows.map((row) => ({
      label: layerLabel(row.layer),
      value: row.score,
    })), { yLabel: rows[0]?.score_label || "score" });
    els.probeRows.innerHTML = rows.map((row) => `
      <tr>
        <td><code>${escapeHtml(row.layer)}</code></td>
        <td>${fmt(row.score)}</td>
        <td>${escapeHtml(row.score_label)}</td>
      </tr>
    `).join("");
    els.probeStatus.textContent = `${factorLabel(payload.factor)} | ${payload.summary}`;
  } catch (err) {
    els.probeStatus.textContent = "Unavailable";
    els.probeRows.innerHTML = "";
    drawBarChart(els.probeChart, []);
    els.error.textContent = err.message;
  }
}

async function loadFeature() {
  try {
    els.featureStatus.textContent = "Loading";
    const payload = await getFeatures({
      layer: els.featureLayer.value || "final_norm",
      factor: els.featureFactor.value || "freq",
      feature: els.featureSelect.value || null,
      summary: "last",
    });
    syncSelect(
      els.featureSelect,
      (payload.top_features || []).map((row) => [String(row.feature), `#${row.feature} corr ${fmt(row.score, 3)}`])
    );
    els.featureSelect.value = String(payload.feature);
    drawHistogram(els.featureHistogram, payload.histogram || []);
    els.featureCorrelations.innerHTML = (payload.correlations || []).slice(0, 8).map((row) => `
      <tr>
        <td>${escapeHtml(factorLabel(row.factor))}</td>
        <td>${fmt(row.corr)}</td>
      </tr>
    `).join("");
    drawFeatureExamples(payload.examples || []);
    els.featureStatus.textContent = `${layerLabel(payload.layer)} | feature ${payload.feature}`;
  } catch (err) {
    els.featureStatus.textContent = "Unavailable";
    els.featureExamples.innerHTML = "";
    els.featureCorrelations.innerHTML = "";
    drawHistogram(els.featureHistogram, []);
    els.error.textContent = err.message;
  }
}

async function runIntervention() {
  try {
    const scale = Number(els.interventionScale.value || 0);
    els.interventionStatus.textContent = "Running";
    const payload = await getIntervention({
      case: els.interventionCase.value || "sine",
      target: els.interventionTarget.value || "blocks.0.attn",
      scale,
    });
    els.interventionScaleLabel.textContent = fmt(payload.scale, 2);
    els.interventionDelta.textContent = fmt(payload.delta);
    drawChart(els.interventionChart, {
      actual: (payload.points || []).map((row) => ({ x: row.t, y: row.actual })),
      base: (payload.points || []).map((row) => ({ x: row.t, y: row.base })),
      intervened: (payload.points || []).map((row) => ({ x: row.t, y: row.intervened })),
    }, { colors: ["#17202a", "#2563eb", "#b42318"] });
    els.interventionStatus.textContent = `${payload.case} | ${targetLabel(payload.target)}`;
  } catch (err) {
    els.interventionStatus.textContent = "Unavailable";
    drawChart(els.interventionChart, {});
    els.error.textContent = err.message;
  }
}

function drawHeatmap(canvas, matrix, patchSize) {
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, width, height);
  if (!matrix.length) {
    ctx.fillStyle = "#657080";
    ctx.font = "14px system-ui";
    ctx.fillText("No attention matrix", 24, 36);
    return;
  }
  const n = matrix.length;
  const pad = { left: 58, right: 18, top: 28, bottom: 48 };
  const cell = Math.min((width - pad.left - pad.right) / n, (height - pad.top - pad.bottom) / n);
  const maxValue = Math.max(...matrix.flat(), 1e-8);
  for (let y = 0; y < n; y += 1) {
    for (let x = 0; x < n; x += 1) {
      const intensity = Math.min(1, matrix[y][x] / maxValue);
      const r = Math.round(244 - intensity * 214);
      const g = Math.round(246 - intensity * 118);
      const b = Math.round(248 - intensity * 81);
      ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
      ctx.fillRect(pad.left + x * cell, pad.top + y * cell, Math.ceil(cell), Math.ceil(cell));
    }
  }
  ctx.strokeStyle = "#d7dde5";
  ctx.strokeRect(pad.left, pad.top, n * cell, n * cell);
  ctx.fillStyle = "#657080";
  ctx.font = "12px system-ui";
  ctx.fillText("key patch", pad.left, height - 16);
  ctx.save();
  ctx.translate(18, pad.top + n * cell);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("query patch", 0, 0);
  ctx.restore();
  ctx.fillText(`patch size ${patchSize}`, pad.left, 18);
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
  renderBaselines(data.history || []);
  renderFamilyMetrics(data.history || []);
  renderPredictions(data.predictions || {});
  renderReplay(data.snapshots || []);
  const config = activeConfig(data);
  renderDataWorkspace(config);
  renderTrainingSchedule(config);
  renderNetwork(config);
  renderDataPreview(config);
  renderInterpretControls(config);
  if (!state.runsLoaded) renderRuns();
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
    const status = state.latest?.status;
    render(status === "paused" ? await api("/api/resume") : await api("/api/start", payloadFromForm()));
  } catch (err) {
    els.error.textContent = err.message;
  }
});

document.querySelector("#pause").addEventListener("click", async () => render(await api("/api/pause")));
document.querySelector("#stop").addEventListener("click", async () => render(await api("/api/stop")));
document.querySelector("#save").addEventListener("click", async () => render(await api("/api/save")));
document.querySelector("#refresh-runs").addEventListener("click", renderRuns);
document.querySelector("#load-attention").addEventListener("click", loadAttention);
document.querySelector("#load-probes").addEventListener("click", loadProbes);
document.querySelector("#load-feature").addEventListener("click", loadFeature);
document.querySelector("#run-intervention").addEventListener("click", runIntervention);
document.querySelector("#save-data-config").addEventListener("click", saveDataConfig);
document.querySelector("#clear-data-configs").addEventListener("click", clearSavedDataConfigs);

els.dataPreset.addEventListener("change", () => applyDataPreset(els.dataPreset.value));

els.predictionMode.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-mode]");
  if (!button) return;
  state.predictionMode = button.dataset.mode;
  els.predictionMode.querySelectorAll("button").forEach((item) => {
    item.classList.toggle("active", item === button);
  });
  renderPredictions(state.latest?.predictions || {});
  renderReplay(state.latest?.snapshots || []);
});

els.interventionScale.addEventListener("input", () => {
  els.interventionScaleLabel.textContent = fmt(Number(els.interventionScale.value || 0), 2);
});

els.featureFactor.addEventListener("change", () => {
  els.featureSelect.innerHTML = "";
});

els.featureLayer.addEventListener("change", () => {
  els.featureSelect.innerHTML = "";
});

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
    if (button.dataset.tab === "runs") renderRuns();
    if (button.dataset.tab === "interpret") {
      loadProbes();
      loadFeature();
      runIntervention();
      loadAttention();
    }
  });
});

function handleFormConfigChange() {
  if (els.form.querySelector("input:disabled")) return;
  if (document.activeElement !== els.dataPreset) els.dataPreset.value = "custom";
  state.networkKey = null;
  state.dataPreviewKey = null;
  const config = payloadFromForm();
  renderDataWorkspace(config);
  renderTrainingSchedule(config);
  renderNetwork(config);
  renderDataPreview(config);
}

els.form.addEventListener("input", handleFormConfigChange);
els.form.addEventListener("change", handleFormConfigChange);

refresh();
setInterval(refresh, 800);
