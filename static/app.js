(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const dropzone = $("#dropzone");
  const browseTestBtn = $("#browseTestBtn");
  const queueEl = $("#queue");
  const queueChips = $("#queueChips");
  const queueCount = $("#queueCount");
  const clearQueueBtn = $("#clearQueue");
  const analyzeBtn = $("#analyzeBtn");
  const analyzeBtnLabel = $("#analyzeBtnLabel");
  const progressEl = $("#progress");
  const progressLabel = $("#progressLabel");
  const progressBar = $("#progressBar");
  const progressPct = $("#progressPct");
  const alertEl = $("#alert");
  const summaryEl = $("#summary");
  const statsEl = $("#stats");
  const summarySub = $("#summarySub");
  const resultsEl = $("#results");
  const modal = $("#modal");
  const modalImg = $("#modalImg");
  const modalClose = $("#modalClose");
  const toasts = $("#toasts");
  const exportCsvBtn = $("#exportCsv");
  const exportZipBtn = $("#exportZip");
  const library = $("#library");
  const libraryGrid = $("#libraryGrid");
  const libraryTotal = $("#libraryTotal");
  const librarySelection = $("#librarySelection");
  const libraryAnalyze = $("#libraryAnalyze");
  const libraryClose = $("#libraryClose");
  const libraryCancel = $("#libraryCancel");
  const librarySelectAll = $("#librarySelectAll");
  const libraryClear = $("#libraryClear");

  const state = {
    queue: [],          // {id, file?, testName?, url}
    results: [],        // result objects (+ _previewUrl, _id)
    batchId: null,
    busy: false,
    seq: 0,
    library: [],        // [{name, url}]
    selected: new Set(),
  };

  const DECISION_LABEL = {
    approve: "Approved",
    partial: "Partially approved",
    reject: "Rejected",
    manual_review: "Manual review",
  };

  const OCR_SOURCE_LABEL = {
    local_rapidocr: "On-device RapidOCR",
    cache: "Sample OCR cache",
  };

  const CATEGORY_LABEL = {
    consultation: "Consultation",
    diagnostics: "Diagnostics",
    pharmacy: "Pharmacy",
    excluded: "Excluded",
  };

  const esc = (value) => String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");

  const money = (value) => {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
    const n = Number(value);
    return "₹" + n.toLocaleString("en-IN", { maximumFractionDigits: 2 });
  };

  const plainMoney = (value) => {
    if (value === null || value === undefined) return "—";
    return Number(value).toLocaleString("en-IN", { maximumFractionDigits: 2 });
  };

  function toast(message, kind = "") {
    const el = document.createElement("div");
    el.className = "toast" + (kind === "err" ? " err" : "");
    el.textContent = message;
    toasts.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transform = "translateY(6px)";
      el.style.transition = "all .3s";
      setTimeout(() => el.remove(), 320);
    }, 3600);
  }

  function showAlert(message) {
    if (!message) { alertEl.hidden = true; alertEl.textContent = ""; return; }
    alertEl.hidden = false;
    alertEl.textContent = message;
  }

  /* ----------------------------- splash ----------------------------- */
  const splash = $("#splash");
  const splashShownAt = performance.now();
  let splashDismissed = false;
  function dismissSplash() {
    if (splashDismissed || !splash) return;
    splashDismissed = true;
    splash.classList.add("hide");
    document.body.classList.remove("splashing");
    setTimeout(() => splash.remove(), 700);
  }
  window.addEventListener("load", () => {
    // Keep the brand splash up briefly so it reads as intentional on fast refreshes.
    const wait = Math.max(0, 1000 - (performance.now() - splashShownAt));
    setTimeout(dismissSplash, wait);
  });
  setTimeout(dismissSplash, 3200);

  /* ----------------------------- queue ----------------------------- */
  function addFiles(fileList) {
    const incoming = Array.from(fileList || []);
    if (!incoming.length) return;
    showAlert("");
    for (const file of incoming) {
      if (!file.type.startsWith("image/") && !/\.(jpe?g|png|webp|bmp|tiff?)$/i.test(file.name)) {
        toast(`${file.name}: not an image file`, "err");
        continue;
      }
      if (file.size > 15 * 1024 * 1024) {
        toast(`${file.name}: larger than 15 MB`, "err");
        continue;
      }
      state.queue.push({
        id: ++state.seq,
        file,
        url: URL.createObjectURL(file),
      });
    }
    renderQueue();
  }

  function addTestSelection(names) {
    if (!names.length) return;
    showAlert("");
    for (const name of names) {
      if (state.queue.some((q) => q.testName === name)) continue;
      state.queue.push({
        id: ++state.seq,
        testName: name,
        url: `/api/test-image/${encodeURIComponent(name)}`,
      });
    }
    renderQueue();
  }

  function queuedName(item) {
    return item.testName || (item.file ? item.file.name : "bill");
  }

  function removeQueued(id) {
    const idx = state.queue.findIndex((q) => q.id === id);
    if (idx === -1) return;
    if (state.queue[idx].file) URL.revokeObjectURL(state.queue[idx].url);
    state.queue.splice(idx, 1);
    renderQueue();
  }

  function renderQueue() {
    const n = state.queue.length;
    queueEl.hidden = n === 0;
    analyzeBtn.disabled = n === 0 || state.busy;
    queueCount.textContent = `${n} bill${n === 1 ? "" : "s"} ready`;
    queueChips.innerHTML = "";
    for (const item of state.queue) {
      const name = queuedName(item);
      const chip = document.createElement("div");
      chip.className = "file-chip";
      chip.innerHTML = `
        <img src="${item.url}" alt="" />
        <span class="chip-name" title="${esc(name)}">${esc(name)}</span>
        <button type="button" aria-label="Remove ${esc(name)}" data-remove="${item.id}">×</button>`;
      queueChips.appendChild(chip);
    }
  }

  queueChips.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-remove]");
    if (btn) removeQueued(Number(btn.dataset.remove));
  });

  clearQueueBtn.addEventListener("click", () => {
    for (const item of state.queue) {
      if (item.file) URL.revokeObjectURL(item.url);
    }
    state.queue = [];
    renderQueue();
  });

  /* ----------------------------- upload events ----------------------------- */
  dropzone.addEventListener("click", () => openLibrary());
  dropzone.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); openLibrary(); }
  });
  browseTestBtn.addEventListener("click", () => openLibrary());
  ["dragenter", "dragover"].forEach((name) => {
    dropzone.addEventListener(name, (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((name) => {
    dropzone.addEventListener(name, (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (ev) => {
    const dt = ev.dataTransfer;
    if (dt && dt.files) addFiles(dt.files);
  });
  window.addEventListener("dragover", (ev) => ev.preventDefault());
  window.addEventListener("drop", (ev) => ev.preventDefault());

  /* ----------------------------- bills/test picker ----------------------------- */
  async function openLibrary() {
    if (state.busy) return;
    showAlert("");
    state.selected.clear();
    libraryGrid.innerHTML = `<div class="lib-empty">Loading bills from bills/test…</div>`;
    libraryTotal.textContent = "…";
    library.hidden = false;
    updateLibrarySelection();
    try {
      const res = await fetch("/api/test-images");
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `Server error ${res.status}`);
      state.library = data.images || [];
      libraryTotal.textContent = state.library.length;
      renderLibrary();
    } catch (err) {
      libraryTotal.textContent = "0";
      libraryGrid.innerHTML = `<div class="lib-empty">Could not load bills/test: ${esc(err.message || "unknown error")}</div>`;
    }
  }

  function closeLibrary() {
    library.hidden = true;
    state.selected.clear();
  }

  function renderLibrary() {
    if (!state.library.length) {
      libraryGrid.innerHTML = `<div class="lib-empty">No bill images found under bills/test.</div>`;
      return;
    }
    libraryGrid.innerHTML = state.library.map((img) => `
      <button class="lib-item${state.selected.has(img.name) ? " selected" : ""}" type="button"
              data-name="${esc(img.name)}" aria-pressed="${state.selected.has(img.name)}">
        <span class="lib-check" aria-hidden="true"></span>
        <img src="${esc(img.url)}" alt="${esc(img.name)}" loading="lazy" />
        <span class="lib-name">${esc(img.name)}</span>
      </button>`).join("");
  }

  function updateLibrarySelection() {
    const n = state.selected.size;
    librarySelection.textContent = `${n} selected`;
    libraryAnalyze.disabled = n === 0 || state.busy;
    libraryAnalyze.textContent = n ? `Analyze ${n} selected` : "Analyze selected";
  }

  libraryGrid.addEventListener("click", (ev) => {
    const item = ev.target.closest(".lib-item");
    if (!item) return;
    const name = item.dataset.name;
    if (state.selected.has(name)) state.selected.delete(name);
    else state.selected.add(name);
    item.classList.toggle("selected", state.selected.has(name));
    item.setAttribute("aria-pressed", String(state.selected.has(name)));
    updateLibrarySelection();
  });

  librarySelectAll.addEventListener("click", () => {
    state.selected = new Set(state.library.map((img) => img.name));
    renderLibrary();
    updateLibrarySelection();
  });
  libraryClear.addEventListener("click", () => {
    state.selected.clear();
    renderLibrary();
    updateLibrarySelection();
  });
  libraryAnalyze.addEventListener("click", () => {
    const names = [...state.selected];
    if (!names.length) return;
    closeLibrary();
    addTestSelection(names);
    analyzeQueued();
  });
  libraryClose.addEventListener("click", closeLibrary);
  libraryCancel.addEventListener("click", closeLibrary);
  library.addEventListener("click", (ev) => { if (ev.target === library) closeLibrary(); });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && !library.hidden) closeLibrary();
  });

  /* ----------------------------- progress ----------------------------- */
  function setBusy(busy) {
    state.busy = busy;
    analyzeBtn.disabled = busy || state.queue.length === 0;
    browseTestBtn.disabled = busy;
    analyzeBtnLabel.textContent = busy ? "Analyzing…" : "Analyze bills";
    libraryAnalyze.disabled = busy || state.selected.size === 0;
    progressEl.hidden = !busy;
    if (!busy) {
      progressBar.style.width = "0%";
      progressPct.textContent = "0%";
    }
  }

  function setProgress(done, total, label) {
    const pct = total ? Math.round((done / total) * 100) : 0;
    progressBar.style.width = `${pct}%`;
    progressPct.textContent = `${pct}%`;
    if (label) progressLabel.textContent = label;
  }

  /* ----------------------------- analyze ----------------------------- */
  async function analyzeQueued() {
    if (state.busy || !state.queue.length) return;
    showAlert("");
    const items = state.queue.slice();
    setBusy(true);
    setProgress(0, items.length, `Reading ${queuedName(items[0])}…`);
    let batchId = null;
    let failures = 0;
    for (let i = 0; i < items.length; i++) {
      const item = items[i];
      const name = queuedName(item);
      setProgress(i, items.length, `Reading ${name} (${i + 1} of ${items.length})…`);
      try {
        const fd = new FormData();
        if (item.testName) fd.append("test_files", JSON.stringify([item.testName]));
        else fd.append("files", item.file, item.file.name);
        fd.append("reset", i === 0 ? "1" : "0");
        if (batchId) fd.append("batch_id", batchId);
        const res = await fetch("/api/analyze", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `Server error ${res.status}`);
        if (data.batch_id) batchId = data.batch_id;
        for (const result of data.results || []) {
          result._id = ++state.seq;
          result._previewUrl = item.url;
          state.results.push(result);
          if (result.error) failures += 1;
        }
      } catch (err) {
        failures += 1;
        state.results.push({
          _id: ++state.seq,
          _previewUrl: item.url,
          file: name,
          error: err.message || "Analyze failed",
        });
      }
      setProgress(i + 1, items.length, `Reading ${name} (${i + 1} of ${items.length})…`);
      renderAll();
    }
    // Analyzed files leave the queue; keep their object/API URLs alive for result thumbnails.
    state.queue = [];
    renderQueue();
    setBusy(false);
    renderAll();
    if (failures) toast(`${failures} bill${failures === 1 ? "" : "s"} could not be analyzed`, "err");
    else toast(`Analyzed ${items.length} bill${items.length === 1 ? "" : "s"}`);
  }

  async function analyzeTestDirect(name) {
    if (state.busy) return;
    showAlert("");
    setBusy(true);
    setProgress(15, 100, `Reading ${name}…`);
    try {
      const fd = new FormData();
      fd.append("reset", "1");
      fd.append("test_files", JSON.stringify([name]));
      const res = await fetch("/api/analyze", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `Server error ${res.status}`);
      for (const result of data.results || []) {
        result._id = ++state.seq;
        result._previewUrl = `/api/test-image/${encodeURIComponent(name)}`;
        state.results.push(result);
      }
      setProgress(100, 100, `${name} analyzed`);
      renderAll();
      const card = resultsEl.lastElementChild;
      if (card) card.scrollIntoView({ behavior: "smooth", block: "center" });
      if (new URLSearchParams(location.hash.replace(/^#/, "")).get("open") === "1" && card) {
        const toggle = card.querySelector("[data-toggle]");
        if (toggle) toggle.click();
      }
    } catch (err) {
      toast(err.message || "Analysis failed", "err");
    }
    setBusy(false);
  }

  analyzeBtn.addEventListener("click", analyzeQueued);

  /* ----------------------------- render ----------------------------- */
  function renderAll() {
    renderSummary();
    renderResults();
  }

  function renderSummary() {
    const valid = state.results.filter((r) => !r.error && r.prediction);
    summaryEl.hidden = state.results.length === 0;
    if (!state.results.length) return;
    const counts = { approve: 0, partial: 0, reject: 0, manual_review: 0 };
    let eligible = 0;
    let printed = 0;
    for (const r of valid) {
      counts[r.prediction.decision] = (counts[r.prediction.decision] || 0) + 1;
      eligible += Number(r.prediction.eligible_amount || 0);
      printed += Number(r.prediction.printed_total || 0);
    }
    const failed = state.results.length - valid.length;
    summarySub.textContent = `${valid.length} bill${valid.length === 1 ? "" : "s"} processed${failed ? ` · ${failed} failed` : ""} · ${money(printed)} billed`;
    statsEl.innerHTML = `
      <div class="stat"><div class="stat-num">${valid.length}</div><div class="stat-label">Bills</div></div>
      <div class="stat s-approved"><div class="stat-num">${counts.approve}</div><div class="stat-label">Approved</div></div>
      <div class="stat s-partial"><div class="stat-num">${counts.partial}</div><div class="stat-label">Partial</div></div>
      <div class="stat s-reject"><div class="stat-num">${counts.reject}</div><div class="stat-label">Rejected</div></div>
      <div class="stat s-review"><div class="stat-num">${counts.manual_review}</div><div class="stat-label">Review</div></div>
      <div class="stat s-eligible"><div class="stat-num">${money(eligible)}</div><div class="stat-label">Eligible payout</div></div>`;
    exportCsvBtn.disabled = valid.length === 0;
    exportZipBtn.disabled = valid.length === 0;
  }

  function lineItemsHtml(bill, checks) {
    const items = bill.line_items || [];
    if (!items.length) return `<div class="meta"><div class="v muted">No line items were parsed.</div></div>`;
    const rows = items.map((it) => `
      <tr>
        <td>${esc(it.description)}</td>
        <td><span class="cat-pill cat-${esc(it.category)}">${esc(CATEGORY_LABEL[it.category] || it.category)}</span></td>
        <td class="num">${esc(it.qty ?? 1)}</td>
        <td class="num">${money(it.amount)}</td>
      </tr>`).join("");
    const sum = checks.line_items_sum ?? items.reduce((a, b) => a + Number(b.amount || 0), 0);
    const printed = checks.printed_total ?? bill.printed_total;
    const mismatch = printed !== null && printed !== undefined && Math.abs(Number(sum) - Number(printed)) > 0.99;
    return `
      <table class="items-table">
        <thead><tr><th>Description</th><th>Category</th><th class="num">Qty</th><th class="num">Amount</th></tr></thead>
        <tbody>${rows}</tbody>
        <tfoot>
          <tr class="sum-row">
            <td colspan="3">Line items total ${mismatch ? `<span class="sum-mismatch">≠ printed ${money(printed)}</span>` : `<span class="sum-ok">✓ matches printed ${money(printed)}</span>`}</td>
            <td class="num">${money(sum)}</td>
          </tr>
        </tfoot>
      </table>`;
  }

  function breakdownHtml(checks) {
    const rows = [
      { key: "consultation", label: "Consultation", total: checks.consultation_total, allowed: checks.consultation_allowed, cls: "m-cons" },
      { key: "diagnostics", label: "Diagnostics", total: checks.diagnostics_total, allowed: checks.diagnostics_allowed, cls: "m-diag" },
      { key: "pharmacy", label: "Pharmacy", total: checks.pharmacy_total, allowed: checks.pharmacy_allowed, cls: "m-pharm" },
      { key: "excluded", label: "Excluded", total: checks.excluded_total, allowed: 0, cls: "m-excl" },
    ];
    const maxTotal = Math.max(1, ...rows.map((r) => Number(r.total || 0)));
    const allowedTotal = rows.reduce((sum, r) => sum + Number(r.allowed || 0), 0);
    const billed = Number(checks.printed_total || 0);
    const coveredPct = billed > 0 ? Math.min(100, (allowedTotal / billed) * 100) : 0;
    return `
      <div class="breakdown">
        ${rows.map((r) => {
          const total = Number(r.total || 0);
          const allowed = Number(r.allowed || 0);
          const pct = Math.max(0, Math.min(100, (allowed / maxTotal) * 100));
          const partial = total > 0 && allowed < total;
          return `<div class="bd-row${total === 0 ? " bd-empty" : ""}">
            <span class="bd-label">${r.label}</span>
            <span class="bd-meter"><i class="${r.cls}" style="width:${pct}%"></i></span>
            <span class="bd-val">${money(allowed)} <span class="bd-total">/ ${money(total)}</span>${partial ? `<em class="bd-cut">cut</em>` : ""}</span>
          </div>`;
        }).join("")}
      </div>
      <div class="payout-strip">
        <div class="payout-strip-copy">
          <span>Eligible payout</span>
          <b>${money(allowedTotal)}</b>
        </div>
        <div class="payout-strip-meter" title="${Math.round(coveredPct)}% of the printed total is covered">
          <i style="width:${coveredPct}%"></i>
        </div>
        <span class="payout-strip-note">${Math.round(coveredPct)}% of ${money(billed)} billed</span>
      </div>`;
  }

  function snapshotHtml(b, p, ocr) {
    const rx = b.prescription_attached;
    const rxText = rx === true ? "Attached" : rx === false ? "Not attached" : "Not applicable";
    return `
      <dl class="kv-list">
        <dt>Bill type</dt><dd><span class="mini-tag">${esc(b.bill_type || "unknown")}</span></dd>
        <dt>Patient</dt><dd>${esc(p.patient_name || "—")}</dd>
        <dt>Provider</dt><dd>${esc(p.provider_name || "—")}</dd>
        <dt>Doctor</dt><dd>${esc(b.doctor_name || "—")}</dd>
        <dt>Bill number</dt><dd class="mono">${esc(p.bill_number || "—")}</dd>
        <dt>Bill date</dt><dd class="mono">${esc(p.bill_date || "—")}</dd>
        <dt>Prescription</dt><dd>${esc(rxText)}</dd>
        <dt>OCR</dt><dd>${esc(OCR_SOURCE_LABEL[ocr.source] || ocr.source || "OCR")} · ${(Number(ocr.confidence || 0) * 100).toFixed(0)}%</dd>
      </dl>`;
  }

  function decisionTraceHtml(decision, checks, reasons, eligible) {
    const traceReasons = reasons.length
      ? `<ul class="trace-reasons">${reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>`
      : `<div class="trace-clear">✓ Every item is covered — nothing deducted.</div>`;
    return `
      <div class="trace-head">
        <span class="badge badge-${esc(decision)}">${esc(DECISION_LABEL[decision] || decision)}</span>
        <span class="trace-amount">${money(eligible ?? checks.eligible_amount)}</span>
      </div>
      ${traceReasons}
      <dl class="kv-list trace-kv">
        <dt>Line items sum</dt><dd>${money(checks.line_items_sum)}</dd>
        <dt>Printed total</dt><dd>${money(checks.printed_total)}</dd>
      </dl>`;
  }

  function resultCardHtml(result) {
    if (result.error) {
      return `
        <article class="error-card" data-id="${result._id}">
          <div class="err-ico">!</div>
          <div><b>${esc(result.file)}</b><span>${esc(result.error)}</span></div>
        </article>`;
    }
    const p = result.prediction || {};
    const b = result.bill || {};
    const d = result.decision || {};
    const checks = d.checks || {};
    const ocr = result.ocr || {};
    const decision = p.decision || d.decision || "manual_review";
    const reasons = p.reasons || d.reasons || [];
    const isDup = reasons.some((r) => /duplicate/i.test(r));
    const rx = b.prescription_attached;
    const rxText = rx === true ? "Yes — attached" : rx === false ? "No" : "Not applicable";
    const typeLabel = b.bill_type ? `${b.bill_type} bill` : "bill";
    const thumb = result._previewUrl
      ? `<img class="thumb" src="${esc(result._previewUrl)}" alt="Preview of ${esc(p.file)}" data-zoom="${esc(result._previewUrl)}" />`
      : `<div class="thumb-fallback">${esc(p.file || "Bill")}</div>`;

    const reasonHtml = reasons.length
      ? reasons.map((r) => `<span class="reason ${isDup ? "dup" : ""}">${esc(r)}</span>`).join("")
      : `<span class="reason ok">✓ Fully covered — no deductions</span>`;

    const warnings = [...(b.warnings || []), ...((ocr.warnings || []).filter((w) => !(b.warnings || []).includes(w)))];
    const warnHtml = warnings.length
      ? `<ul class="warn-list">${warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>`
      : "";

    return `
      <article class="result-card decision-${esc(decision)}" data-id="${result._id}">
        <span class="decision-accent" aria-hidden="true"></span>
        <div class="thumb-wrap">${thumb}</div>
        <div class="bill-body">
          <div class="bill-head">
            <div class="bill-title">
              <span class="bill-file">${esc(p.file || result.file)}</span>
              <span class="bill-type">${esc(typeLabel)}</span>
              <span class="badge badge-${esc(decision)}">${esc(DECISION_LABEL[decision] || decision)}</span>
            </div>
            <div class="payout">
              <div class="payout-num">${money(p.eligible_amount)}</div>
              <div class="payout-label">Eligible payout</div>
            </div>
          </div>

          <div class="meta-grid">
            <div class="meta"><div class="k">Patient</div><div class="v">${esc(p.patient_name || "—")}</div></div>
            <div class="meta"><div class="k">Provider</div><div class="v">${esc(p.provider_name || "—")}</div></div>
            <div class="meta"><div class="k">Bill number</div><div class="v">${esc(p.bill_number || "—")}</div></div>
            <div class="meta"><div class="k">Bill date</div><div class="v">${esc(p.bill_date || "—")}</div></div>
            <div class="meta"><div class="k">Printed total</div><div class="v">${money(p.printed_total)}</div></div>
            <div class="meta"><div class="k">Prescription</div><div class="v">${esc(rxText)}</div></div>
          </div>

          <div class="reasons">${reasonHtml}</div>

          <div class="bill-tools">
            <button class="toggle-btn" type="button" data-toggle="${result._id}" aria-expanded="false">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="m6 9 6 6 6-6"/></svg>
              Audit details
            </button>
            <span class="ocr-note">${esc(OCR_SOURCE_LABEL[ocr.source] || ocr.source || "OCR")} · confidence ${(Number(ocr.confidence || 0) * 100).toFixed(0)}% · ${esc(ocr.token_count ?? 0)} text regions</span>
          </div>

          <div class="details" data-details="${result._id}" hidden>
            <section class="detail-block">
              <div class="detail-head">
                <h4>Line items &amp; categories</h4>
                <span class="detail-chip">${(b.line_items || []).length} item${(b.line_items || []).length === 1 ? "" : "s"}</span>
              </div>
              ${lineItemsHtml(b, checks)}
              ${warnHtml}
            </section>

            <div class="detail-cards">
              <section class="detail-card">
                <h4>Coverage breakdown</h4>
                ${breakdownHtml(checks)}
              </section>
              <section class="detail-card">
                <h4>Claim snapshot</h4>
                ${snapshotHtml(b, p, ocr)}
              </section>
              <section class="detail-card">
                <h4>Decision trace</h4>
                ${decisionTraceHtml(decision, checks, reasons, p.eligible_amount)}
              </section>
            </div>

            <details class="ocr-details">
              <summary>
                <span class="ocr-summary-main">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7V5a1 1 0 0 1 1-1h14a1 1 0 0 1 1 1v2M9 20h6M12 4v16"/></svg>
                  Raw OCR text
                </span>
                <span class="ocr-summary-meta">${esc(ocr.token_count ?? 0)} text regions · ${(Number(ocr.confidence || 0) * 100).toFixed(0)}% confidence</span>
                <svg class="ocr-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="m6 9 6 6 6-6"/></svg>
              </summary>
              <pre class="raw-text">${esc(ocr.text || "No OCR text available.")}</pre>
            </details>
          </div>
        </div>
      </article>`;
  }

  function renderResults() {
    if (!state.results.length) { resultsEl.innerHTML = ""; return; }
    // Render only new cards incrementally to preserve open toggles.
    const existing = new Set(Array.from(resultsEl.children).map((c) => c.dataset.id));
    for (const result of state.results) {
      if (existing.has(String(result._id))) continue;
      const wrap = document.createElement("div");
      wrap.innerHTML = resultCardHtml(result).trim();
      const card = wrap.firstElementChild;
      if (card) resultsEl.appendChild(card);
    }
  }

  resultsEl.addEventListener("click", (ev) => {
    const toggle = ev.target.closest("[data-toggle]");
    if (toggle) {
      const id = toggle.dataset.toggle;
      const details = resultsEl.querySelector(`[data-details="${id}"]`);
      if (!details) return;
      const open = details.hidden;
      details.hidden = !open;
      toggle.classList.toggle("open", open);
      toggle.setAttribute("aria-expanded", String(open));
      return;
    }
    const zoom = ev.target.closest("[data-zoom]");
    if (zoom) {
      modalImg.src = zoom.dataset.zoom;
      modal.hidden = false;
    }
  });

  modalClose.addEventListener("click", () => { modal.hidden = true; });
  modal.addEventListener("click", (ev) => { if (ev.target === modal) modal.hidden = true; });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") modal.hidden = true; });

  /* ----------------------------- export ----------------------------- */
  async function downloadExport(endpoint, filename) {
    const valid = state.results.filter((r) => !r.error && r.prediction);
    if (!valid.length) { toast("Nothing to export yet", "err"); return; }
    try {
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ results: valid }),
      });
      if (!res.ok) throw new Error(`Export failed (${res.status})`);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1500);
      toast(`Downloaded ${filename}`);
    } catch (err) {
      toast(err.message || "Export failed", "err");
    }
  }

  exportCsvBtn.addEventListener("click", () => downloadExport("/api/export/csv", "zenruva_claim_predictions.csv"));
  exportZipBtn.addEventListener("click", () => downloadExport("/api/export/zip", "zenruva_predictions.zip"));

  /* ----------------------------- init ----------------------------- */
  // Deep link for demos: /#test=bill_101.jpg opens that bills/test image directly.
  const params = new URLSearchParams(location.hash.replace(/^#/, ""));
  const hashTest = params.get("test");
  if (hashTest) setTimeout(() => analyzeTestDirect(hashTest), 350);
  else if (params.get("browse") === "1") setTimeout(() => openLibrary(), 350);
})();
