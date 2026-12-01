const esc = (s) =>
  String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

let selectedFile = null;
let allDiseases = [];

// Tabs
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab, .tab-panel").forEach((el) => el.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "history") loadHistory();
    if (btn.dataset.tab === "kb" && allDiseases.length === 0) loadKB();
  });
});

// System health
async function checkHealth() {
  try {
    const r = await fetch("/api/health");
    const h = await r.json();
    const badge = document.getElementById("statusBadge");
    badge.textContent = h.classifier_loaded
      ? `Model Ready (${h.unet_loaded ? "U-Net" : "HSV"} + ${h.db_backend})`
      : `Severity Mode (${h.db_backend})`;
  } catch {
    document.getElementById("statusBadge").textContent = "Offline";
  }
}
checkHealth();

// File upload & drag/drop
const fileInput = document.getElementById("fileInput");
const dropZone = document.getElementById("dropZone");
const previewImg = document.getElementById("previewImg");
const previewEmpty = document.getElementById("previewEmpty");

function setFile(file) {
  if (!file) return;
  selectedFile = file;
  previewImg.src = URL.createObjectURL(file);
  previewImg.hidden = false;
  previewEmpty.hidden = true;
}

fileInput.addEventListener("change", (e) => setFile(e.target.files[0]));
dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("drag"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag");
  if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
});

// Live weather lookup
document.getElementById("fetchWeatherBtn").addEventListener("click", async () => {
  const city = document.getElementById("cityInput").value.trim();
  const locEl = document.getElementById("weatherLoc");
  if (!city) {
    locEl.textContent = "Enter a city name first.";
    return;
  }
  locEl.textContent = "Fetching weather…";
  try {
    const r = await fetch(`/api/weather?city=${encodeURIComponent(city)}`);
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || "Lookup failed");
    document.getElementById("tempInput").value = j.temp_c ?? "";
    document.getElementById("humInput").value = j.humidity ?? "";
    document.getElementById("rainInput").value = j.rain_mm ?? 0;
    locEl.textContent = `Loaded weather for ${j.location}`;
  } catch (err) {
    locEl.textContent = `Weather error: ${err.message}`;
  }
});

// Run diagnosis
document.getElementById("analyseBtn").addEventListener("click", async () => {
  if (!selectedFile) return alert("Please select a leaf image first.");
  const out = document.getElementById("resultArea");
  out.innerHTML = `<div class="card">Analysing leaf image…</div>`;

  const fd = new FormData();
  fd.append("file", selectedFile);
  fd.append("lang", document.getElementById("langSelect").value);
  fd.append("crop_hint", document.getElementById("cropHint").value);
  const t = document.getElementById("tempInput").value;
  const h = document.getElementById("humInput").value;
  const rVal = document.getElementById("rainInput").value;
  if (t !== "") fd.append("temp_c", t);
  if (h !== "") fd.append("humidity", h);
  if (rVal !== "") fd.append("rain_mm", rVal);

  try {
    const res = await fetch("/api/predict", { method: "POST", body: fd });
    const j = await res.json();
    if (!res.ok) throw new Error(j.detail || "Prediction failed");
    renderResult(j);
  } catch (err) {
    out.innerHTML = `<div class="card">Error: ${esc(err.message)}</div>`;
  }
});

function renderResult(j) {
  const rec = j.recommendation;
  const warnings = (j.quality?.warnings || [])
    .map((w) => `<div class="alert">⚠ ${esc(w)}</div>`)
    .join("");
  const notice = j.model_notice ? `<div class="alert">ℹ ${esc(j.model_notice)}</div>` : "";

  const top3Html = (j.top3 || []).length
    ? j.top3
        .map(
          (t) => `<div class="bar-row">
            <div class="bar-label"><span>${esc(t.class.replace(/___/g, " — ").replace(/_/g, " "))}</span><span>${(t.p * 100).toFixed(1)}%</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:${(t.p * 100).toFixed(1)}%"></div></div>
          </div>`
        )
        .join("")
    : `<p class="muted small">Classifier weights not trained yet — showing segmentation &amp; severity estimate.</p>`;

  const gradcamBox = j.gradcam_png_b64
    ? `<figure class="img-box"><img src="data:image/png;base64,${j.gradcam_png_b64}" alt="Grad-CAM"><figcaption>Grad-CAM Explanation</figcaption></figure>`
    : "";

  const weatherCard = j.weather_risk
    ? `<div class="card">
        <h3>Environmental Disease Risk</h3>
        <span class="pill pill-${esc(j.weather_risk.level)}">${esc(j.weather_risk.level)} Risk</span>
        <p class="small">${esc(j.weather_risk.advisory)}</p>
        <p class="muted small">Temp: ${j.weather_risk.inputs.temp_c}°C · Humidity: ${j.weather_risk.inputs.humidity}% · Rain: ${j.weather_risk.inputs.rain_mm} mm (heuristic)</p>
      </div>`
    : "";

  document.getElementById("resultArea").innerHTML = `
    ${warnings}
    ${notice}
    <div class="grid-2">
      <div class="card">
        <div class="muted small">${esc(rec.crop)} · ${esc(rec.cause)}</div>
        <div class="big-title">${esc(rec.disease)}</div>
        ${j.confidence != null ? `<p>Confidence: <strong>${(j.confidence * 100).toFixed(1)}%</strong></p>` : ""}
        <p class="small">${esc(rec.symptoms)}</p>
        ${top3Html}
      </div>

      <div class="card">
        <h3>Severity Estimation</h3>
        <div class="big-title">${j.severity_pct}% <span class="pill pill-${esc(j.severity_level)}">${esc(j.severity_level)}</span></div>
        <div class="bar-track" style="margin:10px 0"><div class="bar-fill" style="width:${Math.min(j.severity_pct, 100)}%"></div></div>
        <p class="muted small">Affected pixels: ${j.lesion_pixels} / ${j.leaf_pixels} (${esc(j.segmentation_method)})</p>
        <p class="muted small">Thresholds (0–5% Low, 5–20% Moderate, &gt;20% High) are illustrative.</p>
      </div>
    </div>

    <div class="card">
      <h3>Visual Evidence</h3>
      <div class="grid-3">
        <figure class="img-box"><img src="data:image/png;base64,${j.original_png_b64}" alt="Original"><figcaption>Original (256×256)</figcaption></figure>
        <figure class="img-box"><img src="data:image/png;base64,${j.overlay_png_b64}" alt="Lesion Overlay"><figcaption>Highlighted Affected Region</figcaption></figure>
        ${gradcamBox}
      </div>
    </div>

    ${weatherCard}

    <div class="card">
      <h3>Recommended Next Steps</h3>
      <ol>${rec.steps.map((s) => `<li>${esc(s)}</li>`).join("")}</ol>
      <p class="muted small">${esc(rec.disclaimer)}</p>
    </div>
  `;
}

// History tab
async function loadHistory() {
  const r = await fetch("/api/history?limit=50");
  const data = await r.json();
  const s = data.stats;

  document.getElementById("historyStats").innerHTML = `
    <div class="kpi"><div class="muted small">Total Scans</div><div class="val">${s.total_scans}</div></div>
    <div class="kpi"><div class="muted small">Avg Severity</div><div class="val">${s.avg_severity_pct}%</div></div>
    <div class="kpi"><div class="muted small">High Severity Cases</div><div class="val">${s.by_severity?.High || 0}</div></div>
  `;

  const sevBars = ["Low", "Moderate", "High"]
    .map((lvl) => {
      const cnt = s.by_severity?.[lvl] || 0;
      const pct = s.total_scans ? Math.round((100 * cnt) / s.total_scans) : 0;
      return `<div class="bar-row"><div class="bar-label"><span>${lvl}</span><span>${cnt}</span></div><div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div></div>`;
    })
    .join("");

  const disBars = Object.entries(s.by_disease || {})
    .slice(0, 5)
    .map(([name, cnt]) => {
      const pct = s.total_scans ? Math.round((100 * cnt) / s.total_scans) : 0;
      return `<div class="bar-row"><div class="bar-label"><span>${esc(name)}</span><span>${cnt}</span></div><div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div></div>`;
    })
    .join("");

  document.getElementById("historyCharts").innerHTML = `
    <div class="kpi"><h3>Severity Distribution</h3>${sevBars}</div>
    <div class="kpi"><h3>Top Conditions</h3>${disBars || '<p class="muted small">No scans yet.</p>'}</div>
  `;

  const tbody = document.querySelector("#historyTable tbody");
  tbody.innerHTML = data.items
    .map(
      (it) => `<tr>
        <td>${esc(it.created_at.slice(0, 19).replace("T", " "))}</td>
        <td>${esc(it.crop)}</td>
        <td>${esc(it.disease_name)}</td>
        <td>${it.confidence != null ? (it.confidence * 100).toFixed(1) + "%" : "—"}</td>
        <td>${it.severity_pct}% (${esc(it.severity_level)})</td>
        <td>${esc(it.weather_risk_level || "—")}</td>
      </tr>`
    )
    .join("");
}

document.getElementById("clearHistoryBtn").addEventListener("click", async () => {
  await fetch("/api/history", { method: "DELETE" });
  loadHistory();
});

// Knowledge Base tab
async function loadKB() {
  const r = await fetch("/api/diseases");
  const data = await r.json();
  allDiseases = data.diseases || [];
  renderKB();
}

function renderKB() {
  const crop = document.getElementById("cropFilter").value;
  const items = crop === "All" ? allDiseases : allDiseases.filter((d) => d.crop === crop);
  document.getElementById("kbGrid").innerHTML = items
    .map(
      (d) => `<div class="kb-item">
        <span class="pill ${d.healthy ? "pill-Low" : "pill-Moderate"}">${esc(d.crop)}</span>
        <h3>${esc(d.name)}</h3>
        <div class="muted small">${esc(d.cause)}</div>
        <p class="small">${esc(d.symptoms)}</p>
      </div>`
    )
    .join("");
}
document.getElementById("cropFilter").addEventListener("change", renderKB);
