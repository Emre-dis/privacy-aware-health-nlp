const state = {
  records: [],
  patients: [],
  selectedPatient: null,
  availableSamples: [],
  selectedSampleId: null,
  selectionMode: "patient",
  latestAnalysis: null,
};

function getEl(id) {
  const element = document.getElementById(id);
  if (!element) {
    console.error(`[ui] Element bulunamadi: ${id}`);
  }
  return element;
}

function safeSetHTML(id, html) {
  const element = getEl(id);
  if (!element) return;
  element.innerHTML = html;
}

function safeSetText(id, text) {
  const element = getEl(id);
  if (!element) return;
  element.textContent = text;
}

function emptyState(title, description, icon = "*") {
  return `
    <div class="empty-state">
      <div class="empty-state-icon">${icon}</div>
      <div class="empty-state-title">${title}</div>
      <div class="empty-state-copy">${description}</div>
    </div>
  `;
}

async function postJson(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload || {}),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || data.message || `HTTP ${response.status}`);
  }
  return data;
}

function setStatus(text) {
  safeSetText("status-message", text);
}

function getSelectedSourceMode() {
  return getEl("source-mode")?.value || "ENABIZ_SOURCE";
}

function getSelectedDatasetName() {
  return getEl("dataset-name")?.value || "custom_real_dataset";
}

function getSelectedProviderMode() {
  return getEl("provider-mode")?.value || "auto";
}

function renderFileSelection(containerId, files, emptyTitle, emptyCopy, icon) {
  if (!files.length) {
    safeSetHTML(containerId, emptyState(emptyTitle, emptyCopy, icon));
    return;
  }
  const html = Array.from(files)
    .slice(0, 20)
    .map(
      (file) => `
    <div class="doc-item">
      <strong>${file.name}</strong>
      <div class="doc-meta">${Math.max(1, Math.round(file.size / 1024))} KB</div>
    </div>
  `,
    )
    .join("");
  safeSetHTML(containerId, html);
}

function syncModePanels() {
  const isEnabiz = getSelectedSourceMode() === "ENABIZ_SOURCE";
  getEl("enabiz-mode-panel")?.classList.toggle("hidden", !isEnabiz);
  getEl("dataset-mode-panel")?.classList.toggle("hidden", isEnabiz);
}

async function fetchModelStatus() {
  try {
    const response = await fetch(`/model-status?provider_mode=${getSelectedProviderMode()}&working_mode=compare`);
    const data = await response.json();
    const active = data.active_trained_model || {};
    safeSetHTML(
      "model-status",
      `
      <strong>Durum:</strong> ${data.status_message || "-"}<br>
      <strong>Aktif fine-tuned model:</strong> ${active.label || "Yok"}<br>
      <strong>Turetilen base model:</strong> ${active.base_model_ref || "-"}<br>
      <strong>Checkpoint:</strong> ${active.artifact_dir || "-"}<br>
      <strong>Calisma zamani:</strong> ${active.created_at || "-"}<br>
      <strong>Inference hazirligi:</strong> ${data.inference_ready ? "Hazir" : "Hazir degil"}<br>
      <strong>Secilen saglayici:</strong> ${data.selected_provider || "-"}<br>
      <strong>Secilen model:</strong> ${data.selected_model || "-"}<br>
      <strong>Secim nedeni:</strong> ${data.selection_reason || "-"}
    `,
    );
  } catch (error) {
    safeSetText("model-status", `Model durumu alinamadi: ${error.message}`);
  }
  await fetchAvailableSamples();
}

async function fetchAvailableSamples() {
  try {
    const response = await fetch("/available-samples");
    const data = await response.json();
    state.availableSamples = data.samples || [];
    renderPatientSelect(state.patients, state.availableSamples);
  } catch (error) {
    console.error("[ui] available samples alinamadi", error);
  }
}

async function handleScan() {
  setStatus("Kaynak taraniyor...");
  try {
    const data = await postJson("/scan-source", {
      source_mode: getSelectedSourceMode(),
      dataset_name: getSelectedDatasetName(),
    });
    const docs = data.documents || [];
    renderSelectedSources(docs);
    setStatus(data.message || "Tarama tamamlandi.");
  } catch (error) {
    setStatus(`Tarama hatasi: ${error.message}`);
  }
}

async function handleFetch() {
  setStatus("Veri cekiliyor...");
  try {
    const formData = new FormData();
    formData.append("source_mode", getSelectedSourceMode());
    formData.append("dataset_name", getSelectedDatasetName());
    const fileInput = getSelectedSourceMode() === "ENABIZ_SOURCE" ? getEl("enabiz-files") : getEl("dataset-files");
    Array.from(fileInput?.files || []).forEach((file) => formData.append("files", file));
    const response = await fetch("/fetch", { method: "POST", body: formData });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Veri cekilemedi.");
    }
    state.records = data.records || [];
    state.patients = data.patients || [];
    state.selectedPatient = data.selected_patient || state.patients[0]?.patient_key || null;
    renderPatientSelect(state.patients, state.availableSamples);
    updatePatientView();
    setStatus(`${data.record_count || 0} kayit normalize edildi.`);
  } catch (error) {
    setStatus(`Veri cekme hatasi: ${error.message}`);
  }
}

function renderPatientSelect(patients, samples = []) {
  const select = getEl("patient-select");
  if (!select) return;
  if (!patients.length && !samples.length) {
    select.innerHTML = `<option value="">Once veri cek</option>`;
    select.disabled = true;
    safeSetText("patient-section-help", "Veri cekildikten veya train disi test ornekleri hazirlandiktan sonra aktif olur.");
    return;
  }
  const patientGroup = patients.length
    ? `<optgroup label="Canli Kayitlar">${patients
        .map((patient) => `<option value="patient:${patient.patient_key}">${patient.patient_label}</option>`)
        .join("")}</optgroup>`
    : "";
  const sampleGroup = samples.length
    ? `<optgroup label="Train Disi Test Ornekleri">${samples
        .map(
          (sample) =>
            `<option value="sample:${sample.sample_id}">${sample.label || sample.sample_id} - ${sample.sample_type || "sample"}${sample.has_image ? " - gorsel" : ""}</option>`,
        )
        .join("")}</optgroup>`
    : "";
  select.innerHTML = `${patientGroup}${sampleGroup}`;
  select.disabled = false;
  if (state.selectionMode === "sample" && state.selectedSampleId) {
    select.value = `sample:${state.selectedSampleId}`;
  } else if (state.selectedPatient) {
    select.value = `patient:${state.selectedPatient}`;
  } else if (patients.length) {
    state.selectedPatient = patients[0].patient_key;
    state.selectionMode = "patient";
    select.value = `patient:${state.selectedPatient}`;
  } else if (samples.length) {
    state.selectedSampleId = samples[0].sample_id;
    state.selectionMode = "sample";
    select.value = `sample:${state.selectedSampleId}`;
  }
  safeSetText("patient-section-help", `${patients.length} hasta, ${samples.length} train disi test ornegi bulundu.`);
}

function currentPatientRecords() {
  return state.records.filter(
    (record) => record.patient_key === state.selectedPatient || record.patient_key === "shared_context",
  );
}

function currentSelectedSample() {
  return state.availableSamples.find((sample) => sample.sample_id === state.selectedSampleId) || null;
}

function renderSelectedSources(records) {
  const visible = records.filter((record) => record.patient_key !== "shared_context");
  if (!visible.length) {
    safeSetHTML("selected-sources-content", emptyState("Henuz veri yok", "Belgeler burada listelenecek.", "KG"));
    return;
  }
  const html = visible
    .slice(0, 20)
    .map(
      (record) => `
    <div class="doc-item">
      <strong>${record.filename || "-"}</strong>
      <div class="doc-meta">${record.document_type || "-"} - ${record.modality || "-"} - ${record.source_name || "-"}</div>
    </div>
  `,
    )
    .join("");
  safeSetHTML("selected-sources-content", html);
}

function renderPatientSummaryFromRecords(records) {
  const visible = records.filter((record) => record.patient_key !== "shared_context");
  if (!visible.length) {
    safeSetHTML("patient-summary", emptyState("Henuz veri yok", "Hasta ozeti burada gorunecek.", "HZ"));
    return;
  }
  const label = state.patients.find((item) => item.patient_key === state.selectedPatient)?.patient_label || "Hasta";
  safeSetHTML(
    "patient-summary",
    `
    <div class="doc-item">
      <strong>${label}</strong>
      <div class="doc-meta">${visible.length} kayit - Veri hazir</div>
    </div>
    <div class="privacy-banner">Bu cikti bilgilendirme amaclidir, tibbi tani yerine gecmez.</div>
  `,
  );
}

function renderSampleSummary(sample) {
  if (!sample) {
    safeSetHTML("patient-summary", emptyState("Henuz veri yok", "Hasta ozeti burada gorunecek.", "HZ"));
    safeSetHTML("selected-sources-content", emptyState("Henuz veri yok", "Belgeler burada listelenecek.", "KG"));
    safeSetHTML("privacy-summary", emptyState("Henuz veri yok", "Privacy filtresi ozeti burada gorunecek.", "GZ"));
    return;
  }
  safeSetHTML(
    "patient-summary",
    `
    <div class="doc-item">
      <strong>${sample.label || sample.sample_id}</strong>
      <div class="doc-meta">Train disi test ornegi - ${sample.sample_type || "-"}</div>
      <div class="doc-meta">Kaynak: ${sample.source_dataset || "-"}</div>
    </div>
    <div class="privacy-banner">Bu cikti bilgilendirme amaclidir, tibbi tani yerine gecmez.</div>
  `,
  );
  safeSetHTML(
    "selected-sources-content",
    `
    <div class="doc-item">
      <strong>${sample.sample_type || "sample"}</strong>
      <div class="doc-meta">${sample.has_image ? "Gorsel destekli" : "Text/Numeric"} - ${sample.source_dataset || "-"}</div>
      <div class="doc-meta">${sample.context_text || sample.target_preview || "Ozet yok."}</div>
    </div>
  `,
  );
  safeSetHTML(
    "privacy-summary",
    `
    <div class="privacy-item">
      <div class="privacy-item-title">${sample.label || sample.sample_id}</div>
      <div class="privacy-item-copy">${sample.target_preview || "Train disi test ornegi inference icin hazir."}</div>
      <div class="privacy-item-badges"><span class="privacy-chip">Test split ornegi</span></div>
    </div>
  `,
  );
}

function updatePatientView() {
  if (state.selectionMode === "sample") {
    renderSampleSummary(currentSelectedSample());
    return;
  }
  const records = currentPatientRecords();
  renderSelectedSources(records);
  renderPatientSummaryFromRecords(records);
  renderPrivacySummary(records);
}

async function handleAnalyze() {
  setStatus("Temiz Turkce klinik yorum hazirlaniyor...");
  try {
    const data = await postJson("/analyze", {
      selected_patient: state.selectionMode === "patient" ? state.selectedPatient : null,
      selected_sample_id: state.selectionMode === "sample" ? state.selectedSampleId : null,
      provider_mode: getSelectedProviderMode(),
      working_mode: "compare",
      pipeline: "all",
    });
    state.latestAnalysis = data;
    renderAnalysis(data);
    setStatus(data.message || "Klinik yorum hazirlandi.");
  } catch (error) {
    setStatus(`Yorumlama hatasi: ${error.message}`);
  }
}

function renderPrivacySummary(records) {
  const visible = records.filter((record) => record.patient_key !== "shared_context");
  if (!visible.length) {
    safeSetHTML("privacy-summary", emptyState("Henuz veri yok", "Privacy filtresi ozeti burada gorunecek.", "GZ"));
    return;
  }
  const html = visible
    .slice(0, 8)
    .map(
      (record) => `
    <div class="privacy-item">
      <div class="privacy-item-title">${record.filename || "-"}</div>
      <div class="privacy-item-copy">${record.extracted_summary || "Ozet yok."}</div>
      <div class="privacy-item-badges"><span class="privacy-chip">Gizlilik filtresi uygulandi</span></div>
    </div>
  `,
    )
    .join("");
  safeSetHTML("privacy-summary", html);
}

function formatModelResultCard(pipeline) {
  if (!pipeline) return "Sonuc bulunamadi.";
  return [
    `Durum: ${pipeline.status || "-"}`,
    `Saglayici / Model: ${pipeline.provider || "-"} / ${pipeline.model || "-"}`,
    `Sure: ${pipeline.latency_seconds ?? 0} sn`,
    `Aciklama: ${pipeline.reason || pipeline.summary_note || "-"}`,
    "",
    pipeline.output?.output_text || "Henuz cikti yok.",
  ].join("\n");
}

function renderFinalClinicalComment(finalInterpretation = {}) {
  const headline = finalInterpretation.headline || "Final Turkce Klinik Yorum";
  const summary = finalInterpretation.general_summary_tr || finalInterpretation.general_summary || "Henuz yorum uretilemedi.";
  const mainPoints = Array.isArray(finalInterpretation.key_findings_tr)
    ? finalInterpretation.key_findings_tr
    : Array.isArray(finalInterpretation.main_points)
      ? finalInterpretation.main_points
      : [];
  const clinicalMeaning = finalInterpretation.clinical_meaning_tr || finalInterpretation.clinical_meaning || "Klinik anlam degerlendirmesi henuz olusmadi.";
  const limitations = Array.isArray(finalInterpretation.limitations_tr)
    ? finalInterpretation.limitations_tr
    : Array.isArray(finalInterpretation.limitations)
      ? finalInterpretation.limitations
      : [];
  const safeNote = finalInterpretation.safety_note_tr || finalInterpretation.safe_note || "Bu cikti bilgilendirme amaclidir, tibbi tani yerine gecmez.";

  safeSetHTML(
    "final-clinical-comment",
    `
    <div class="doc-item">
      <strong>${headline}</strong>
      <div class="doc-meta">Son kullanici icin duzenlenmis klinik ozet</div>
    </div>
    <div class="result-section">
      <strong>Kisa genel ozet:</strong>
      <p>${summary}</p>
    </div>
    <div class="result-section">
      <strong>Onemli bulgular:</strong>
      ${mainPoints.length ? `<ul>${mainPoints.map((point) => `<li>${point}</li>`).join("")}</ul>` : "<p>Belirgin bulgu sinirli.</p>"}
    </div>
    <div class="result-section">
      <strong>Olasi klinik anlam:</strong>
      <p>${clinicalMeaning}</p>
    </div>
    <div class="result-section">
      <strong>Eksik veri / sinirliliklar:</strong>
      ${limitations.length ? `<ul>${limitations.map((item) => `<li>${item}</li>`).join("")}</ul>` : "<p>Belirgin ek sinirlilik bildirimi yok.</p>"}
    </div>
    <div class="privacy-banner">${safeNote}</div>
  `,
  );
}

function renderAnalysis(data) {
  if (data.selected_sample) {
    renderSampleSummary({
      sample_id: data.selected_sample.sample_id,
      label: data.patient_summary?.patient_label || data.selected_sample.sample_id,
      sample_type: data.selected_sample.sample_type,
      source_dataset: data.selected_sample.source_dataset,
      has_image: Boolean(data.selected_sample.image_path),
      context_text: data.selected_sample.context_text,
      target_preview: data.selected_sample.target_text,
    });
  } else {
    renderPatientSummaryFromRecords(data.records || []);
  }
  renderFinalClinicalComment(data.final_interpretation || {});
  safeSetText("baseline-result", formatModelResultCard(data.pipelines?.baseline));
  safeSetText("specialist-result", formatModelResultCard(data.pipelines?.specialist));
  safeSetText("judge-result", formatModelResultCard(data.pipelines?.judge));
  renderComparisonTable(data.comparison || {});
  renderCharts(data.charts || {});
}

function renderComparisonTable(comparison) {
  const rows = comparison.rows || [];
  if (!rows.length) {
    safeSetHTML(
      "comparison-table-body",
      `<tr><td colspan="8">${emptyState("Henuz veri yok", comparison.reason || "Karsilastirma sonucu burada gorunecek.", "KR")}</td></tr>`,
    );
    return;
  }
  safeSetHTML(
    "comparison-table-body",
    rows
      .map(
        (row) => `
    <tr>
      <td>${row.pipeline_name || "-"}</td>
      <td>${row.coverage_score ?? "-"}</td>
      <td>${row.clarity_score ?? "-"}</td>
      <td>${row.privacy_safety_score ?? "-"}</td>
      <td>${row.consistency_score ?? "-"}</td>
      <td>${row.clinical_usefulness_score ?? "-"}</td>
      <td>${row.latency_seconds ?? "-"}</td>
      <td>${row.final_comment || "-"}</td>
    </tr>
  `,
      )
      .join(""),
  );
}

function renderBarChart(containerId, items) {
  if (!items.length) {
    safeSetHTML(containerId, emptyState("Henuz grafik yok", "Grafik burada gorunecek.", "GR"));
    return;
  }
  const maxValue = Math.max(...items.map((item) => Number(item.value || 0) || 1), 1);
  safeSetHTML(
    containerId,
    items
      .map(
        (item) => `
    <div class="chart-row">
      <div class="chart-label">${item.label}</div>
      <div class="chart-bar-track"><div class="chart-bar-fill" style="width:${(Number(item.value || 0) / maxValue) * 100}%"></div></div>
      <div class="chart-value">${item.display}</div>
    </div>
  `,
      )
      .join(""),
  );
}

function renderCharts(charts) {
  const scoreChart = charts.pipeline_scores || {};
  if (scoreChart.status !== "completed") {
    safeSetHTML("pipeline-score-chart", emptyState("Chart yok", scoreChart.reason || "Skor grafigi uretilemedi.", "GR"));
  } else {
    const labels = scoreChart.labels || [];
    const metrics = scoreChart.metrics || {};
    const items = labels.map((label, index) => {
      const values = [
        metrics.coverage_score?.[index] || 0,
        metrics.clarity_score?.[index] || 0,
        metrics.privacy_safety_score?.[index] || 0,
        metrics.consistency_score?.[index] || 0,
        metrics.clinical_usefulness_score?.[index] || 0,
      ];
      const avg = values.reduce((acc, value) => acc + value, 0) / values.length;
      return { label, value: avg, display: avg.toFixed(2) };
    });
    renderBarChart("pipeline-score-chart", items);
  }

  const latency = charts.latency || {};
  if (latency.status !== "completed") {
    safeSetHTML("latency-chart", emptyState("Chart yok", latency.reason || "Latency grafigi uretilemedi.", "GR"));
  } else {
    renderBarChart(
      "latency-chart",
      (latency.labels || []).map((label, index) => ({
        label,
        value: Number((latency.values || [])[index] || 0),
        display: `${(latency.values || [])[index] || 0} sn`,
      })),
    );
  }

  const modality = charts.modality_composition || {};
  renderBarChart(
    "patient-modality-chart",
    (modality.labels || []).map((label, index) => ({
      label,
      value: Number((modality.values || [])[index] || 0),
      display: `${(modality.values || [])[index] || 0}`,
    })),
  );

  const abnormal = charts.abnormal_lab_counts || {};
  renderBarChart(
    "abnormal-lab-chart",
    (abnormal.labels || []).map((label, index) => ({
      label,
      value: Number((abnormal.values || [])[index] || 0),
      display: `${(abnormal.values || [])[index] || 0}`,
    })),
  );
}

async function savePrivacyTerms() {
  try {
    const terms = (getEl("privacy-terms")?.value || "")
      .split("\n")
      .map((item) => item.trim())
      .filter(Boolean);
    const data = await postJson("/privacy-terms", { sensitive_terms: terms });
    setStatus(`${data.sensitive_terms.length} hassas terim kaydedildi.`);
  } catch (error) {
    setStatus(`Gizlilik ayari hatasi: ${error.message}`);
  }
}

function togglePrivacyPanel() {
  const panel = getEl("privacy-panel");
  const button = getEl("privacy-toggle-button");
  if (!panel || !button) return;
  const willOpen = panel.classList.contains("hidden");
  panel.classList.toggle("hidden");
  button.setAttribute("aria-expanded", willOpen ? "true" : "false");
}

function togglePrivacySummary() {
  const content = getEl("privacy-summary-content");
  const header = getEl("privacy-summary-header");
  if (!content || !header) return;
  const willOpen = content.classList.contains("hidden");
  content.classList.toggle("hidden");
  header.setAttribute("aria-expanded", willOpen ? "true" : "false");
}

function bindEvents() {
  getEl("source-mode")?.addEventListener("change", syncModePanels);
  getEl("scan-button")?.addEventListener("click", handleScan);
  getEl("fetch-button")?.addEventListener("click", handleFetch);
  getEl("analyze-button")?.addEventListener("click", handleAnalyze);
  getEl("provider-mode")?.addEventListener("change", fetchModelStatus);
  getEl("patient-select")?.addEventListener("change", (event) => {
    const value = event.target.value || "";
    if (value.startsWith("sample:")) {
      state.selectionMode = "sample";
      state.selectedSampleId = value.replace("sample:", "");
      state.selectedPatient = null;
    } else {
      state.selectionMode = "patient";
      state.selectedPatient = value.replace("patient:", "");
      state.selectedSampleId = null;
    }
    updatePatientView();
  });
  getEl("privacy-toggle-button")?.addEventListener("click", togglePrivacyPanel);
  getEl("privacy-summary-header")?.addEventListener("click", togglePrivacySummary);
  getEl("save-privacy-button")?.addEventListener("click", savePrivacyTerms);
  getEl("enabiz-files")?.addEventListener("change", () =>
    renderFileSelection("enabiz-file-list", getEl("enabiz-files")?.files || [], "Henuz veri yok", "e-Nabiz dosyalari burada listelenecek.", "DN"),
  );
  getEl("dataset-files")?.addEventListener("change", () =>
    renderFileSelection("dataset-file-list", getEl("dataset-files")?.files || [], "Henuz veri yok", "Dataset dosyalari burada listelenecek.", "DS"),
  );
}

async function init() {
  bindEvents();
  syncModePanels();
  fetchModelStatus();
  renderFileSelection("enabiz-file-list", [], "Henuz veri yok", "e-Nabiz dosyalari burada listelenecek.", "DN");
  renderFileSelection("dataset-file-list", [], "Henuz veri yok", "Dataset dosyalari burada listelenecek.", "DS");
  renderSelectedSources([]);
  renderPatientSummaryFromRecords([]);
  renderPrivacySummary([]);
  renderComparisonTable({ rows: [], reason: "Karsilastirma sonucu burada gorunecek." });
  renderCharts({});
  renderFinalClinicalComment({});
  safeSetText("baseline-result", "Ham base model cikti ozeti burada gorunecek.");
  safeSetText("specialist-result", "Ham fine-tuned model cikti ozeti burada gorunecek.");
  safeSetText("judge-result", "Hakem degerlendirmesi burada gorunecek.");
  setStatus("Baslamak icin veri sec, cek ve ardindan temiz Turkce klinik yorum uret.");
}

init();
