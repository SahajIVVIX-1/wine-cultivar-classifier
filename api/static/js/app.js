/* Wine Cultivar Classifier dashboard. Vanilla JS, no build step. */
(() => {
  "use strict";

  const COLORS = ["#0072B2", "#E69F00", "#009E73"];
  const $ = (sel, root = document) => root.querySelector(sel);
  const fmt = (v, d = 3) => (v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
  const pct = (v, d = 1) => `${(v * 100).toFixed(d)}%`;
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const state = { features: [], examples: null, metrics: null, misclassified: null };

  async function getJSON(url, opts) {
    const res = await fetch(url, opts);
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = Array.isArray(body.detail)
        ? body.detail.map((d) => `${(d.loc || []).slice(-1)[0]}: ${d.msg}`).join("; ")
        : body.detail || res.statusText;
      throw new Error(detail);
    }
    return body;
  }

  // ------------------------------------------------------------------ form
  function buildFields() {
    const wrap = $("#fields");
    wrap.innerHTML = state.features.map((f) => {
      const id = `f-${f.position}`;
      const range = f.min != null ? `training range ${f.min}–${f.max}` : "";
      return `<div class="field">
        <label for="${id}"><span>${esc(f.label)}</span><span class="idx">#${f.position}</span></label>
        <input id="${id}" name="${esc(f.name)}" type="number" step="any" min="0" inputmode="decimal"
          required autocomplete="off" placeholder="${f.mean != null ? fmt(f.mean, 2) : ""}"
          aria-describedby="${id}-hint" data-min="${f.min ?? ""}" data-max="${f.max ?? ""}">
        <span class="hint" id="${id}-hint">${range}</span>
      </div>`;
    }).join("");
    wrap.addEventListener("input", (e) => e.target.matches("input") && checkRange(e.target));
  }

  function checkRange(input) {
    const v = parseFloat(input.value), lo = parseFloat(input.dataset.min), hi = parseFloat(input.dataset.max);
    const span = hi - lo;
    const far = !Number.isNaN(v) && !Number.isNaN(lo) && (v < lo - 0.5 * span || v > hi + 0.5 * span);
    input.classList.toggle("out-of-range", far);
    input.removeAttribute("aria-invalid");
  }

  function fillSample(values) {
    state.features.forEach((f, i) => {
      const input = $(`#f-${f.position}`);
      input.value = values[i];
      checkRange(input);
    });
    $("#form-error").textContent = "";
  }

  function readForm() {
    const payload = {};
    let firstBad = null;
    for (const f of state.features) {
      const input = $(`#f-${f.position}`);
      const raw = input.value.trim();
      const v = Number(raw);
      const bad = raw === "" || !Number.isFinite(v) || v < 0;
      input.setAttribute("aria-invalid", bad ? "true" : "false");
      if (bad && !firstBad) firstBad = { input, f, raw };
      payload[f.name] = v;
    }
    if (firstBad) {
      firstBad.input.focus();
      const why = firstBad.raw === "" ? "is required" : "must be a non-negative number";
      throw new Error(`${firstBad.f.label} ${why}.`);
    }
    return payload;
  }

  async function onSubmit(e) {
    e.preventDefault();
    const btn = $("#predict-btn"), err = $("#form-error");
    err.textContent = "";
    let payload;
    try { payload = readForm(); } catch (ex) { err.textContent = ex.message; return; }
    btn.disabled = true; btn.classList.add("loading");
    try {
      const res = await getJSON("/predict", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
      });
      renderResult(res, payload);
    } catch (ex) {
      err.textContent = `Prediction failed: ${ex.message}`;
    } finally {
      btn.disabled = false; btn.classList.remove("loading");
    }
  }

  function renderResult(res, payload) {
    const id = res.cultivar_id;
    const probs = Object.entries(res.probabilities).sort((a, b) => a[0] - b[0]);
    $("#result").innerHTML = `
      <div class="result-head">
        <div class="result-swatch" style="background:${COLORS[id]}">${id}</div>
        <div>
          <p class="result-title">${esc(res.cultivar_label)}</p>
          <p class="result-sub">Confidence ${pct(res.confidence)} · ${esc(res.model_name)}</p>
        </div>
      </div>
      ${probs.map(([c, p]) => `
        <div class="prob">
          <div class="prob-top"><span>Cultivar ${c}${Number(c) === id ? " · predicted" : ""}</span><b>${pct(p, 2)}</b></div>
          <div class="prob-track" role="progressbar" aria-label="Probability of cultivar ${c}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${(p * 100).toFixed(1)}">
            <div class="prob-fill" style="background:${COLORS[c]}" data-w="${(p * 100).toFixed(2)}"></div>
          </div>
        </div>`).join("")}
      ${res.confidence < 0.6 ? `<div class="warning">Low confidence: this sample sits near a decision boundary between cultivars.</div>` : ""}
      ${res.warnings.map((w) => `<div class="warning">${esc(w)}</div>`).join("")}
      <details class="raw"><summary>Request and response JSON</summary>
        <pre class="code"><code>POST /predict\n${esc(JSON.stringify(payload, null, 2))}\n\n→ ${esc(JSON.stringify(res, null, 2))}</code></pre>
      </details>`;
    requestAnimationFrame(() => document.querySelectorAll(".prob-fill").forEach((el) => { el.style.width = `${el.dataset.w}%`; }));
  }

  // --------------------------------------------------------------- results
  function renderKPIs(m) {
    const card = m.experiment_summary;
    const t = m.test_metrics;
    const sel = card.selected_model;
    const cvRow = card.cv_summary.find((r) => r.model === sel);
    const [alo, ahi] = t.accuracy_wilson_95ci;
    const [flo, fhi] = t.f1_macro_bootstrap_95ci;
    $("#kpis").innerHTML = [
      ["Selected model", sel, "chosen by 5-fold CV macro-F1"],
      ["CV macro-F1", `${fmt(cvRow.f1_macro_mean)}`, `± ${fmt(cvRow.f1_macro_std)} over 5 folds`],
      ["Test accuracy", pct(t.accuracy), `95% CI ${pct(alo, 1)}–${pct(ahi, 1)} · ${t.n_test - t.n_errors}/${t.n_test} correct`],
      ["Test macro-F1", fmt(t.f1_macro), `95% CI ${fmt(flo, 2)}–${fmt(fhi, 2)} (bootstrap)`],
    ].map(([l, v, s]) => `<div class="kpi"><div class="label">${l}</div><div class="value${String(v).length > 9 ? " text" : ""}">${esc(v)}</div><div class="sub">${s}</div></div>`).join("");
    $("#footer-model").textContent = `Serving: ${sel}`;
  }

  function renderCV(m) {
    const sel = m.experiment_summary.selected_model;
    const rows = m.experiment_summary.cv_summary;
    const body = rows.map((r) => {
      const cls = r.model === sel ? "selected" : (!r.scaled && r.family === "knn") || r.family === "baseline" ? "dim" : "";
      const tag = r.model === sel ? ' <span class="badge">Selected</span>' : "";
      return `<tr class="${cls}"><td>${esc(r.model)}${tag}</td>
        <td>${fmt(r.accuracy_mean)} <span class="pm">± ${fmt(r.accuracy_std)}</span></td>
        <td>${fmt(r.f1_macro_mean)} <span class="pm">± ${fmt(r.f1_macro_std)}</span></td></tr>`;
    }).join("");
    $("#cv-table").innerHTML = `<thead><tr><th>Model</th><th>Accuracy</th><th>Macro-F1</th></tr></thead><tbody>${body}</tbody>`;
  }

  function renderTest(m) {
    const sel = m.experiment_summary.selected_model;
    const body = m.experiment_summary.test_all_models.map((r) => `
      <tr class="${r.model === sel ? "selected" : ""}"><td>${esc(r.model)}${r.model === sel ? ' <span class="badge">Selected</span>' : ""}</td>
      <td>${fmt(r.accuracy)}</td><td>${fmt(r.f1_macro)}</td><td>${fmt(r.log_loss)}</td><td>${r.n_errors}</td></tr>`).join("");
    $("#test-table").innerHTML = `<thead><tr><th>Model</th><th>Accuracy</th><th>Macro-F1</th><th>Log-loss</th><th>Errors</th></tr></thead><tbody>${body}</tbody>`;
    $("#test-note").innerHTML = `One test sample is worth 2.8 percentage points of accuracy. Models differing by a single
      prediction are statistically indistinguishable here, so the choice rests on cross-validation (142 samples, 5 folds) and on
      probability quality (log-loss). The test set confirms the choice. It was not used to make it.`;
  }

  function renderConfusion(m) {
    const cm = m.test_metrics.confusion_matrix;
    const max = Math.max(...cm.flat());
    let html = `<div></div>${[0, 1, 2].map((c) => `<div class="hdr">Pred ${c}</div>`).join("")}`;
    cm.forEach((row, i) => {
      html += `<div class="rowhdr">True ${i}</div>`;
      row.forEach((v, j) => {
        const a = v === 0 ? 0.06 : 0.18 + 0.82 * (v / max);
        const color = i === j ? `rgba(20,33,61,${a})` : v ? `rgba(213,94,0,${0.25 + 0.6 * v / max})` : `rgba(20,33,61,${a})`;
        const fg = a > 0.55 ? "#fff" : "inherit";
        html += `<div class="cell" role="cell" style="background:${color};color:${fg}" aria-label="True ${i}, predicted ${j}: ${v}">${v}</div>`;
      });
    });
    html += `<div></div><div class="axis">Predicted cultivar (rows = true cultivar)</div>`;
    $("#confusion").innerHTML = html;
  }

  function renderPerClass(m) {
    const t = m.test_metrics;
    const body = Object.entries(t.per_class).map(([c, v]) => `<tr><td>${esc(c)}</td><td>${fmt(v.precision)}</td>
      <td>${fmt(v.recall)}</td><td>${fmt(v["f1-score"])}</td><td>${v.support}</td></tr>`).join("");
    $("#perclass-table").innerHTML = `<thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
      <tbody>${body}<tr class="selected"><td>Macro average</td><td colspan="2"></td><td>${fmt(t.f1_macro)}</td><td>${t.n_test}</td></tr></tbody>`;
    const [lo, hi] = t.accuracy_wilson_95ci;
    $("#uncertainty").innerHTML = `<strong>Macro-F1 vs accuracy.</strong> Accuracy pools all predictions, so it is dominated by
      the larger classes. Macro-F1 averages the per-class F1 scores with equal weight, so the error on the smallest cultivar (2) counts
      as much as an error on the largest. With n = ${t.n_test}, the 95% interval for accuracy is ${pct(lo, 1)}–${pct(hi, 1)}.`;
  }

  function renderEDA(m) {
    const e = m.eda_summary;
    const stats = [
      [e.n_samples, "samples"], [e.n_features, "numeric features"], [e.n_classes, "cultivars"],
      [e.missing_values_total, "missing values"], [e.duplicate_rows, "duplicate rows"],
      [`${e.imbalance_ratio_max_to_min}×`, "max/min class ratio"], [`${Math.round(e.scale_ratio_max_std_to_min_std)}×`, "max/min feature std"],
    ];
    $("#eda-stats").innerHTML = stats.map(([v, l]) => `<div class="stat"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");
    const counts = Object.values(e.class_counts).join(" / ");
    $("#eda-summary").textContent = `${e.n_samples} samples · ${e.n_features} numerical features · ${e.n_classes} cultivars (${counts}).`;
  }

  function renderScaling(m) {
    const s = m.scaling_experiment;
    const share = s.distance_share;
    $('[data-bind="share_proline"]').textContent = pct(share.median_share_proline_raw, 1);
    $('[data-bind="share_ci"]').textContent = `${pct(share.median_share_color_intensity_x1000, 1)} of the distance, up from ${pct(share.median_share_color_intensity_raw, 3)}`;
    const ten = s.train_serve_mismatch_final_model.find((r) => r.factor === 10);
    if (ten) {
      const dist = Object.entries(ten.predicted_class_distribution).filter(([, n]) => n > 0).map(([c, n]) => `${n} × ${c}`).join(", ");
      $('[data-bind="mismatch_summary"]').textContent = `${dist} for the 36 test wines (accuracy ${pct(ten.test_accuracy, 1)})`;
    }
    const rows = [...new Set(s.consistent_rescaling.map((r) => r.factor))].map((f) => {
      const raw = s.consistent_rescaling.find((r) => r.factor === f && !r.scaled);
      const sc = s.consistent_rescaling.find((r) => r.factor === f && r.scaled);
      const mm = s.train_serve_mismatch_final_model.find((r) => r.factor === f);
      return `<tr class="${f === 1 ? "selected" : ""}"><td>×${f}</td><td>${fmt(raw.test_accuracy)}</td><td>${raw.predictions_changed_vs_factor_1}</td>
        <td>${fmt(sc.test_accuracy)}</td><td>${sc.predictions_changed_vs_factor_1}</td><td>${fmt(mm.test_accuracy)}</td><td>${mm.predictions_changed}</td></tr>`;
    }).join("");
    $("#scaling-table").innerHTML = `<thead><tr><th>Factor</th><th>KNN raw: acc.</th><th>changed</th><th>KNN scaled: acc.</th><th>changed</th>
      <th>Mismatch: acc.</th><th>changed</th></tr></thead><tbody>${rows}</tbody>`;
  }

  function renderErrors(m) {
    const ea = m.error_analysis;
    const items = [...ea.test_errors, ...ea.cv_out_of_fold_errors];
    $("#error-cards").innerHTML = items.map((x) => {
      const nn = x.nearest_neighbours.map((n) => `<span class="pill"><i class="dot c${n.label}"></i>#${n.index} · d=${fmt(n.distance, 2)}</span>`).join("");
      const atyp = Object.entries(x.most_atypical_features_vs_true_class).map(([f, z]) => `${esc(f)} (z=${z > 0 ? "+" : ""}${z})`).join(", ");
      const drv = x.logit_drivers_towards_prediction
        ? Object.entries(x.logit_drivers_towards_prediction).map(([f, v]) => `${esc(f)} (+${fmt(v, 2)})`).join(", ") : "–";
      const probs = x.probabilities.map((p, i) => `<span class="pill"><i class="dot c${i}"></i>${pct(p, 1)}</span>`).join("");
      return `<article class="card error-card">
        <h4><span>Sample #${x.sample_index}: true ${x.true} → predicted ${x.predicted}</span><span class="src">${esc(x.source)}</span></h4>
        <dl>
          <dt>Probabilities</dt><dd>${probs}</dd>
          <dt>Margin</dt><dd>${fmt(x.margin, 3)}</dd>
          <dt>5 nearest</dt><dd>${nn}</dd>
          <dt>Atypical</dt><dd>${atyp}</dd>
          <dt>Pushed by</dt><dd>${drv}</dd>
        </dl>
      </article>`;
    }).join("") || `<p class="muted">No misclassifications.</p>`;
    if (ea.test_errors.length) state.misclassified = state.features.map((f) => ea.test_errors[0].features[f.name]);
  }

  // -------------------------------------------------------------- lightbox
  function initLightbox() {
    const dlg = $("#lightbox");
    document.addEventListener("click", (e) => {
      const img = e.target.closest(".fig img");
      if (img) {
        $("img", dlg).src = img.src; $("img", dlg).alt = img.alt;
        $(".lightbox-caption", dlg).textContent = img.closest("figure").querySelector("figcaption")?.textContent || "";
        dlg.showModal();
      } else if (e.target === dlg || e.target.matches(".lightbox-close")) dlg.close();
    });
    document.querySelectorAll(".fig img").forEach((img) => img.addEventListener("error", () => {
      img.closest("figure").style.display = "none";
    }));
  }

  // ------------------------------------------------------------------ init
  async function init() {
    initLightbox();
    $("#predict-form").addEventListener("submit", onSubmit);
    $("#predict-form").addEventListener("reset", () => {
      $("#form-error").textContent = "";
      document.querySelectorAll(".field input").forEach((i) => { i.classList.remove("out-of-range"); i.removeAttribute("aria-invalid"); });
    });
    document.querySelectorAll("[data-sample]").forEach((b) => b.addEventListener("click", () => {
      const key = b.dataset.sample;
      if (key === "miss") { if (state.misclassified) fillSample(state.misclassified); return; }
      const ex = state.examples?.examples.find((x) => String(x.true_cultivar) === key);
      if (ex) fillSample(ex.values);
    }));

    try {
      state.features = await getJSON("/features");
      buildFields();
    } catch (ex) { $("#form-error").textContent = `Could not load features: ${ex.message}`; }

    const [examples, metrics] = await Promise.allSettled([getJSON("/examples"), getJSON("/metrics")]);
    if (examples.status === "fulfilled") state.examples = examples.value;
    if (metrics.status === "fulfilled") {
      const m = metrics.value;
      state.metrics = m;
      for (const fn of [renderKPIs, renderCV, renderTest, renderConfusion, renderPerClass, renderEDA, renderScaling, renderErrors]) {
        try { fn(m); } catch (ex) { console.error(fn.name, ex); }
      }
    } else {
      $("#kpis").innerHTML = `<div class="kpi"><div class="label">No metrics yet</div><div class="sub">Run <code>python train.py</code> and reload.</div></div>`;
    }
    $("#curl-snippet code").textContent = `curl -X POST ${location.origin}/predict \\\n  -H "Content-Type: application/json" \\\n  -d @examples/sample_cultivar_0.json`;
  }

  document.addEventListener("DOMContentLoaded", init);
})();
