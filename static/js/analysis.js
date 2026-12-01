/* NeuroDetect – analysis workspace workflow driver
   Drives: upload -> visualize -> extract features -> diagnostic module -> result.
   All values come from the real backend pipeline; nothing here is fabricated. */
(function () {
  "use strict";

  var analysisId = null;
  var qualityRequiresAck = false;

  // ---- element helpers ----------------------------------------------------
  function $(id) { return document.getElementById(id); }
  function show(el) { if (el) el.classList.remove("hidden"); }
  function hide(el) { if (el) el.classList.add("hidden"); }
  function setErr(el, msg) { if (el) { el.textContent = msg; show(el); } }

  function setStep(n, state) {
    var el = document.querySelector('.step[data-step="' + n + '"]');
    if (!el) return;
    el.classList.remove("active", "done");
    if (state) el.classList.add(state);
  }
  function markDone(n) { setStep(n, "done"); }
  function activate(n) { setStep(n, "active"); }

  function fmt(v) {
    if (v === null || v === undefined) return "–";
    if (typeof v === "number") return (Math.round(v * 10000) / 10000).toString();
    return v;
  }

  function renderQuality(q) {
    if (!q) return;
    show($("qualityCard"));
    var score = Number(q.score || 0);
    $("qualityScore").querySelector("b").textContent = score;
    $("qualityScore").className = "quality-score " + (score >= 80 ? "good" : score >= 55 ? "caution" : "poor");
    var facts = $("qualityFacts"); facts.innerHTML = "";
    ["Grade: " + (q.grade || "—"),
     "Sampling: " + fmt(q.sampling_frequency_hz) + " Hz",
     "Duration: " + fmt(q.duration_sec) + " s",
     "Mapped channels: " + fmt(q.valid_channels) + "/" + ((q.required_channels || []).length || 11),
     "Assessed: " + fmt(q.assessed_duration_sec) + " s" + (q.assessment_capped ? " (capped)" : "")]
      .forEach(function (text) { var p = document.createElement("div"); p.className = "pill"; p.textContent = text; facts.appendChild(p); });

    var status = $("qualityStatus");
    status.className = "state " + (q.is_valid ? "ok" : q.analysis_allowed ? "loading" : "err");
    status.textContent = q.is_valid ? "Signal meets the configured processing checks." :
      q.analysis_allowed ? "Analysis is possible, but review the quality warnings before continuing." :
      "This signal cannot safely enter the existing analysis pipeline.";
    var warnings = $("qualityWarnings"); warnings.innerHTML = "";
    (q.warning_details || []).forEach(function (w) {
      var li = document.createElement("li"); li.className = "warning-" + (w.severity || "warning");
      li.textContent = w.message; warnings.appendChild(li);
    });
    if (!(q.warning_details || []).length) {
      var clean = document.createElement("li"); clean.className = "warning-ok";
      clean.textContent = "No configured quality warning was triggered."; warnings.appendChild(clean);
    }

    if (q.chart) { $("qualityChart").src = q.chart; show($("qualityChart")); }
    var body = $("qualityChannelBody"); body.innerHTML = "";
    (q.channels || []).forEach(function (row) {
      var tr = document.createElement("tr");
      tr.innerHTML = "<td><b>" + escapeHtml(row.channel) + "</b></td>" +
        "<td><span class='quality-dot " + escapeHtml(row.status) + "'></span>" + fmt(row.score) + "</td>" +
        "<td class='val'>" + fmt(row.metrics.rms_uv) + "</td>" +
        "<td class='val'>" + fmt(row.metrics.flatline_percent) + "%</td>" +
        "<td class='val'>" + fmt(row.metrics.high_frequency_ratio) + "</td>";
      body.appendChild(tr);
    });
    var method = $("qualityMethod"); method.innerHTML = "";
    (q.methodology || []).forEach(function (item) {
      var p = document.createElement("p");
      p.innerHTML = "<b>" + escapeHtml(item.name) + ":</b> " + escapeHtml(item.method);
      method.appendChild(p);
    });
    qualityRequiresAck = !!q.analysis_allowed && (!q.is_valid || (q.warning_details || []).length > 0);
    if (qualityRequiresAck) show($("qualityAckWrap")); else hide($("qualityAckWrap"));
  }

  function applyIngestResponse(d) {
    if (d.quality) renderQuality(d.quality);
    if (!d.ok) return false;
    analysisId = d.analysis_id;
    $("waveImg").src = d.waveform;
    if (d.raw_waveform) $("rawWaveImg").src = d.raw_waveform; else hide($("rawWaveImg"));
    if (d.comparison_waveform) $("comparisonWaveImg").src = d.comparison_waveform; else hide($("comparisonWaveImg"));
    if (window.NeuroEEGViewer && d.signal_preview) {
      window.NeuroEEGViewer.mount("interactiveViewer", d.signal_preview);
    }
    var m = d.meta || {}, cm = m.channel_map || {};
    var mapped = Object.keys(cm).map(function (k) { return escapeHtml(k) + "→" + escapeHtml(cm[k]); });
    $("fileMeta").innerHTML =
      '<span>File: <b>' + escapeHtml(d.filename) + '</b></span>' +
      '<span>Sampling rate: <b>' + fmt(m.sfreq) + ' Hz</b></span>' +
      '<span>Duration: <b>' + fmt(m.duration_sec) + ' s</b></span>' +
      '<span>Channels: <b>' + fmt(m.n_channels) + '</b></span>' +
      '<span>Montage mapped (<b>' + mapped.length + '</b>): <b>' + (mapped.join(', ') || '?') + '</b></span>';
    $("btnFeatureCsv").href = "/analysis/" + analysisId + "/features.csv";
    markDone(1); activate(2); show($("card-visual"));
    $("qualityCard").scrollIntoView({ behavior: "smooth", block: "start" });
    return true;
  }

  // ---- STEP 1: upload -----------------------------------------------------
  var dropzone = $("dropzone");
  var fileInput = $("fileInput");
  var btnUpload = $("btnUpload");
  var chosenFile = null;

  function pickFile(file) {
    chosenFile = file || null;
    if (chosenFile) {
      $("fileMeta").innerHTML =
        '<span>Selected: <b>' + escapeHtml(chosenFile.name) + '</b></span>' +
        '<span>Size: <b>' + (chosenFile.size / (1024 * 1024)).toFixed(2) + ' MB</b></span>';
      show($("fileMeta"));
      btnUpload.disabled = false;
      hide($("uploadError"));
    } else {
      btnUpload.disabled = true;
    }
  }

  if (dropzone) {
    dropzone.addEventListener("click", function () { fileInput.click(); });
    fileInput.addEventListener("change", function () {
      pickFile(fileInput.files && fileInput.files[0]);
    });
    ["dragenter", "dragover"].forEach(function (ev) {
      dropzone.addEventListener(ev, function (e) {
        e.preventDefault(); e.stopPropagation(); dropzone.classList.add("drag");
      });
    });
    ["dragleave", "drop"].forEach(function (ev) {
      dropzone.addEventListener(ev, function (e) {
        e.preventDefault(); e.stopPropagation(); dropzone.classList.remove("drag");
      });
    });
    dropzone.addEventListener("drop", function (e) {
      var files = e.dataTransfer && e.dataTransfer.files;
      if (files && files.length) { pickFile(files[0]); }
    });
  }

  if (btnUpload) {
    btnUpload.addEventListener("click", function () {
      if (!chosenFile) return;
      hide($("uploadError"));
      show($("uploadLoading"));
      btnUpload.disabled = true;

      var fd = new FormData();
      fd.append("eeg_file", chosenFile);
      // Scope this analysis to the patient whose workspace we're in.
      var wsEl = document.getElementById("analysisWorkspace");
      var patientId = wsEl ? wsEl.getAttribute("data-patient-id") : null;
      if (patientId) fd.append("patient_id", patientId);

      fetch("/upload-eeg", { method: "POST", body: fd })
        .then(toJson)
        .then(function (d) {
          hide($("uploadLoading"));
          if (!applyIngestResponse(d)) { setErr($("uploadError"), d.error || "Upload failed."); btnUpload.disabled = false; return; }
        })
        .catch(function (err) {
          console.error("EEG upload workflow failed", err);
          hide($("uploadLoading"));
          setErr($("uploadError"), "Network error during upload.");
          btnUpload.disabled = false;
        });
    });
  }

  // ---- STEP 2 -> 3 --------------------------------------------------------
  var btnToFeatures = $("btnToFeatures");
  if (btnToFeatures) {
    btnToFeatures.addEventListener("click", function () {
      if (qualityRequiresAck && !$("qualityAck").checked) {
        $("qualityAckWrap").classList.add("ack-required");
        $("qualityAckWrap").scrollIntoView({ behavior: "smooth", block: "center" });
        return;
      }
      markDone(2); activate(3);
      show($("card-features"));
      $("card-features").scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  // ---- STEP 3: extract features ------------------------------------------
  var btnExtract = $("btnExtract");
  if (btnExtract) {
    btnExtract.addEventListener("click", function () {
      if (!analysisId) return;
      hide($("featError"));
      show($("featLoading"));
      btnExtract.disabled = true;

      postJson("/extract-features", { analysis_id: analysisId })
        .then(function (d) {
          hide($("featLoading"));
          btnExtract.disabled = false;
          if (!d.ok) { setErr($("featError"), d.error || "Extraction failed."); return; }

          $("nEpochs").textContent = d.n_epochs;
          var body = $("featBody");
          body.innerHTML = "";
          (d.features || []).forEach(function (r) {
            var tr = document.createElement("tr");
            tr.innerHTML = "<td><b>" + escapeHtml(r.label) + "</b></td>" +
              "<td class='muted'>" + escapeHtml(r.desc || "") + "</td>" +
              "<td class='val'>" + fmt(r.value) + "</td>";
            body.appendChild(tr);
          });
          show($("featResult"));
          btnExtract.textContent = "Re-extract";
          if (window.NeuroAdvanced && d.advanced) {
            show($("advancedPanel"));
            window.NeuroAdvanced.mount("advancedExplorer", d.advanced);
          }

          markDone(3); activate(4);
          show($("card-module"));
          $("card-module").scrollIntoView({ behavior: "smooth", block: "start" });
        })
        .catch(function (err) {
          console.error("Feature extraction workflow failed", err);
          hide($("featLoading")); btnExtract.disabled = false;
          setErr($("featError"), "Network error during feature extraction.");
        });
    });
  }

  // ---- STEP 4: diagnostic modules ----------------------------------------
  function revealResult() {
    markDone(4); activate(5);
    show($("card-result"));
    if (analysisId) $("btnFullResult").href = "/results/" + analysisId;
    $("card-result").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  var btnAlz = $("btnAlz");
  if (btnAlz) {
    btnAlz.addEventListener("click", function () {
      if (!analysisId) return;
      hide($("moduleError")); show($("moduleLoading")); btnAlz.disabled = true;
      postJson("/analyze/alzheimer", { analysis_id: analysisId })
        .then(function (d) {
          hide($("moduleLoading")); btnAlz.disabled = false;
          if (!d.ok) { setErr($("moduleError"), d.error || "Analysis failed."); return; }
          renderAlz(d.result);
          renderXai(d.result.xai);
          revealResult();
        })
        .catch(function (err) {
          console.error("Alzheimer analysis workflow failed", err);
          hide($("moduleLoading")); btnAlz.disabled = false;
          setErr($("moduleError"), "Network error during analysis.");
        });
    });
  }

  var btnDep = $("btnDep");
  if (btnDep) {
    btnDep.addEventListener("click", function () {
      if (!analysisId) return;
      hide($("moduleError")); show($("moduleLoading")); btnDep.disabled = true;
      postJson("/analyze/depression", { analysis_id: analysisId })
        .then(function (d) {
          hide($("moduleLoading")); btnDep.disabled = false;
          if (!d.ok) { setErr($("moduleError"), d.error || "Analysis failed."); return; }
          renderDep(d.result);
          revealResult();
        })
        .catch(function (err) {
          console.error("Depression analysis workflow failed", err);
          hide($("moduleLoading")); btnDep.disabled = false;
          setErr($("moduleError"), "Network error during analysis.");
        });
    });
  }

  function renderAlz(r) {
    var pct = Math.round((r.abnormality_percentage || 0) * 10) / 10;
    var abn = !!r.is_abnormal;
    var ring = $("alzRing");
    ring.style.setProperty("--pct", pct);
    ring.style.setProperty("--col", abn ? "var(--pink)" : "var(--green)");
    $("alzPct").textContent = pct + "%";
    $("alzPct2").textContent = pct + "%";

    var verdict = $("alzVerdict");
    verdict.textContent = r.overall_result || (abn ? "Abnormal pattern" : "Control");
    verdict.className = "verdict " + (abn ? "abn" : "norm");
    $("alzSummary").textContent = r.abnormal_epochs + " of " + r.total_epochs +
      " epochs classified as abnormal.";
    $("alzNorm").textContent = pctStr(r.normal_score);
    $("alzAbn").textContent = pctStr(r.abnormal_score);
    $("alzTotal").textContent = r.total_epochs;
    $("alzAbnN").textContent = r.abnormal_epochs;
    $("alzNormN").textContent = r.normal_epochs;
    $("alzResult2").textContent = abn ? "Abnormal" : "Control";
    show($("alzBlock"));
  }

  function renderDep(r) {
    $("depAsym").textContent = fmt(r.alpha_asymmetry);
    $("depLevel").textContent = r.risk_level || "–";
    $("depIndex").textContent = fmt(r.risk_index);
    $("depExplain").textContent = (r.explanation || "") +
      (r.method ? "  (" + r.method + ")" : "");
    show($("depBlock"));
  }

  function renderXai(x) {
    if (!x || !x.available) return;
    $("xaiEngine").textContent = x.engine || "—";
    $("xaiImportance").src = x.charts.importance;
    $("xaiWaterfall").src = x.charts.waterfall;
    $("xaiSummary").src = x.charts.summary;
    var body = $("xaiBody"); body.innerHTML = "";
    (x.feature_contributions || []).slice(0, 10).forEach(function (row) {
      var tr = document.createElement("tr");
      tr.innerHTML = "<td><b>" + escapeHtml(row.label) + "</b></td>" +
        "<td class='val'>" + fmt(row.mean_feature_value) + "</td>" +
        "<td class='val " + (row.mean_shap >= 0 ? "contrib-pos" : "contrib-neg") + "'>" + fmt(row.mean_shap) + "</td>" +
        "<td>" + escapeHtml(row.direction) + "</td>";
      body.appendChild(tr);
    });
    show($("xaiBlock"));
  }

  function pctStr(x) {
    if (x === null || x === undefined) return "–";
    // Backend already returns these scores as percentages (0–100) summing to 100.
    return (Math.round(x * 10) / 10) + "%";
  }

  // ---- shared fetch helpers ----------------------------------------------
  function toJson(resp) { return resp.json().catch(function () { return { ok: false, error: "Server error." }; }); }
  function postJson(url, payload) {
    return fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    }).then(toJson);
  }
  function escapeHtml(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
})();
