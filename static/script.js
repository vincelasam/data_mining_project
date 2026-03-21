// ── Field references ──────────────────────────────────────────────────────────
const fields = {
  AGE:          document.getElementById("f-age"),
  Urea:         document.getElementById("f-urea"),
  Creatinine:   document.getElementById("f-creatinine"),
  HbA1c:        document.getElementById("f-hba1c"),
  Cholesterol:  document.getElementById("f-cholesterol"),
  Triglycerides:document.getElementById("f-triglycerides"),
  HDL:          document.getElementById("f-hdl"),
  LDL:          document.getElementById("f-ldl"),
  VLDL:         document.getElementById("f-vldl"),
  BMI:          document.getElementById("f-bmi"),
};

const assessBtn   = document.getElementById("assessBtn");
const resultsSection = document.getElementById("results");
const loadingOverlay = document.getElementById("loadingOverlay");

// ── Dataset stats on page load ────────────────────────────────────────────────
window.addEventListener("DOMContentLoaded", () => {
  fetch("/dataset-stats")
    .then(r => r.json())
    .then(data => renderDatasetStats(data))
    .catch(() => {});
});

// ── Assess button ─────────────────────────────────────────────────────────────
assessBtn.addEventListener("click", async () => {
  if (!validateForm()) return;

  const gender = document.querySelector('input[name="gender"]:checked');
  if (!gender) {
    showFormError("Please select a gender.");
    return;
  }

  const payload = { Gender: gender.value === "Male" ? "M" : "F" };
  for (const [key, el] of Object.entries(fields)) {
    payload[key] = parseFloat(el.value);
  }

  // Show loading
  loadingOverlay.classList.add("active");
  assessBtn.disabled = true;

  try {
    const res  = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (data.error) {
      showFormError("Server error: " + data.error);
      return;
    }

    renderResults(data);
    resultsSection.classList.add("show");
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });

  } catch (err) {
    showFormError("Could not connect to server. Is Flask running?");
  } finally {
    loadingOverlay.classList.remove("active");
    assessBtn.disabled = false;
  }
});

// ── Validation ────────────────────────────────────────────────────────────────
function validateForm() {
  let valid = true;
  document.querySelectorAll(".field-error").forEach(e => e.remove());

  for (const [key, el] of Object.entries(fields)) {
    if (!el || el.value.trim() === "" || isNaN(parseFloat(el.value))) {
      showFieldError(el, key + " is required");
      valid = false;
    }
  }
  return valid;
}

function showFieldError(el, msg) {
  const err = document.createElement("span");
  err.className = "field-error";
  err.textContent = msg;
  el.parentElement.appendChild(err);
  el.classList.add("input-error");
  el.addEventListener("input", () => {
    err.remove();
    el.classList.remove("input-error");
  }, { once: true });
}

function showFormError(msg) {
  const existing = document.getElementById("form-error-msg");
  if (existing) existing.remove();
  const div = document.createElement("div");
  div.id = "form-error-msg";
  div.className = "form-error-banner";
  div.textContent = msg;
  assessBtn.parentElement.insertBefore(div, assessBtn);
  setTimeout(() => div.remove(), 5000);
}

// ── Render prediction results ─────────────────────────────────────────────────
function renderResults(data) {
  const { prediction, probabilities, model_accuracy, graphs, user_data } = data;

  // Badge colour
  const badgeClass = {
    "Diabetic":     "badge-danger",
    "Prediabetic":  "badge-warning",
    "Non-diabetic": "badge-success",
  }[prediction] || "badge-info";

  // Build probability bars
  const probBars = Object.entries(probabilities)
    .sort((a,b) => b[1]-a[1])
    .map(([cls, pct]) => {
      const cls2 = { "Diabetic":"prob-red","Prediabetic":"prob-amber","Non-diabetic":"prob-green" }[cls] || "";
      return `
        <div class="prob-row">
          <span class="prob-label">${cls}</span>
          <div class="prob-track">
            <div class="prob-fill ${cls2}" style="width:${pct}%"></div>
          </div>
          <span class="prob-pct">${pct}%</span>
        </div>`;
    }).join("");

  // Graph cards
  const graphMeta = [
    { key: "probability_gauge",    title: "Risk Probability Breakdown" },
    { key: "user_vs_dataset",      title: "Your Values vs Dataset" },
    { key: "feature_distribution", title: "Biomarker Radar Chart" },
    { key: "bmi_hba1c_scatter",    title: "BMI vs HbA1c Position" },
    { key: "age_distribution",     title: "Age Bracket Distribution" },
    { key: "correlation_heatmap",  title: "Feature Correlation Heatmap" },
  ];

  const graphCards = graphMeta.map(({ key, title }) =>
    graphs[key] ? `
      <div class="graph-card">
        <p class="graph-title">${title}</p>
        <img src="${graphs[key]}" alt="${title}" loading="lazy">
      </div>` : ""
  ).join("");

  resultsSection.innerHTML = `
    <h2>Results</h2>
    <p>Your diabetes risk assessment results are shown below.</p>

    <!-- Prediction summary -->
    <div class="result-summary">
      <div class="result-verdict">
        <span class="verdict-label">Prediction</span>
        <span class="verdict-badge ${badgeClass}">${prediction}</span>
      </div>
      <div class="result-meta">
        <div class="meta-chip"><i class="bi bi-activity"></i> BMI: ${user_data.bmi_category}</div>
        <div class="meta-chip"><i class="bi bi-droplet"></i> HbA1c: ${user_data.hba1c_category}</div>
        <div class="meta-chip"><i class="bi bi-calendar3"></i> Age group: ${user_data.age_bracket}</div>
        <div class="meta-chip"><i class="bi bi-cpu"></i> Model accuracy: ${model_accuracy}%</div>
      </div>
    </div>

    <!-- Probability bars -->
    <div class="prob-section">
      <h3 class="sub-heading">Risk Probabilities</h3>
      <div class="prob-list">${probBars}</div>
    </div>

    <!-- Graphs -->
    <div class="graphs-section">
      <h3 class="sub-heading">Visual Analysis</h3>
      <div class="graph-grid">${graphCards}</div>
    </div>
  `;
}

// ── Render dataset overview stats in the Graphs section ──────────────────────
function renderDatasetStats(data) {
  const section = document.getElementById("graphs");
  if (!section) return;

  const { total_samples, status_counts, gender_counts, means_by_status } = data;

  const statusBars = Object.entries(status_counts || {}).map(([cls, cnt]) => {
    const pct = Math.round((cnt / total_samples) * 100);
    const cls2 = { "Diabetic":"prob-red","Prediabetic":"prob-amber","Non-diabetic":"prob-green" }[cls] || "";
    return `
      <div class="prob-row">
        <span class="prob-label">${cls}</span>
        <div class="prob-track">
          <div class="prob-fill ${cls2}" style="width:${pct}%"></div>
        </div>
        <span class="prob-pct">${cnt} (${pct}%)</span>
      </div>`;
  }).join("");

  // Mean HbA1c and BMI per class
  const meanRows = Object.entries(means_by_status || {}).map(([cls, vals]) => `
    <tr>
      <td>${cls}</td>
      <td>${vals["HbA1c (%)"] ?? "—"}</td>
      <td>${vals["BMI"] ?? "—"}</td>
      <td>${vals["HDL (Good)"] ?? "—"}</td>
      <td>${vals["LDL (Bad)"] ?? "—"}</td>
    </tr>`).join("");

  const statsHtml = `
    <div class="dataset-stats">
      <div class="stat-cards">
        <div class="stat-card">
          <span class="stat-number">${total_samples}</span>
          <span class="stat-label">Total patients</span>
        </div>
        <div class="stat-card">
          <span class="stat-number">${gender_counts?.M ?? "—"}</span>
          <span class="stat-label">Male</span>
        </div>
        <div class="stat-card">
          <span class="stat-number">${gender_counts?.F ?? "—"}</span>
          <span class="stat-label">Female</span>
        </div>
        <div class="stat-card">
          <span class="stat-number">${data.model_accuracy}%</span>
          <span class="stat-label">Model accuracy</span>
        </div>
      </div>

      <div class="dataset-split">
        <div class="split-block">
          <h4>Dataset class distribution</h4>
          <div class="prob-list">${statusBars}</div>
        </div>

        <div class="split-block">
          <h4>Average biomarkers by class</h4>
          <div class="table-wrap">
            <table class="stats-table">
              <thead>
                <tr><th>Class</th><th>HbA1c (%)</th><th>BMI</th><th>HDL</th><th>LDL</th></tr>
              </thead>
              <tbody>${meanRows}</tbody>
            </table>
          </div>
        </div>
      </div>

      <p class="dataset-note">
        <i class="bi bi-info-circle"></i>
        Submit the form below to generate personalised graphs comparing your values to this dataset.
      </p>
    </div>`;

  // Insert after the intro paragraph
  const intro = section.querySelector("p");
  if (intro) intro.insertAdjacentHTML("afterend", statsHtml);
  else section.insertAdjacentHTML("beforeend", statsHtml);
}
