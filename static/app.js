// Single-run UI: upload -> poll progress -> verdict/checks/yellow cells -> fix any cell -> one download.
// The job id is kept in the address (#job=...), so a reload or a server restart comes back to the same job.
(() => {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const COLUMNS = ["Serial No", "Voter ID", "Name", "Father Name", "House No", "Age", "Gender", "Other Relation", "Status"];
  let files = [];
  let jobId = null;
  let maxMb = 0;
  let lastResult = null;

  // fetch that never throws: {ok, status, body}; body.detail carries the error text for the person
  const api = async (url, opts) => {
    let r;
    try { r = await fetch(url, opts); } catch (e) { return { ok: false, status: 0, body: { detail: `Cannot reach the server (${e.message}). Is it running?` } }; }
    const text = await r.text();
    let body;
    try { body = text ? JSON.parse(text) : {}; } catch (e) { body = { detail: `${r.status} ${r.statusText}: ${text.slice(0, 200)}` }; }
    return { ok: r.ok, status: r.status, body };
  };
  const errText = (res) => (res.body.errors || []).map((e) => `${e.column}: ${e.error}`).join(" · ") || res.body.detail || `HTTP ${res.status}`;

  const mib = (n) => `${(n / 1048576).toFixed(1)} MiB`;
  const pick = (list) => {
    const all = [...(list || [])];
    const pdfs = all.filter((f) => f.name.toLowerCase().endsWith(".pdf"));
    const tooBig = maxMb ? pdfs.filter((f) => f.size > maxMb * 1048576) : [];
    files = pdfs.filter((f) => !tooBig.includes(f));
    const skipped = all.length - files.length;
    if (!files.length) { $("dropText").textContent = "Please choose PDF files"; $("convertBtn").disabled = true; return; }
    const total = files.reduce((s, f) => s + f.size, 0);
    $("dropText").textContent = files.length === 1 ? `${files[0].name} (${mib(total)})`
      : `${files.length} PDFs selected (${mib(total)}) - they are converted one after another`;
    if (skipped) $("dropText").textContent += ` · ${skipped} skipped (not PDF${tooBig.length ? " or over the limit" : ""})`;
    $("convertBtn").textContent = files.length === 1 ? "Convert to Excel" : `Convert ${files.length} PDFs to Excel`;
    $("convertBtn").disabled = false;
  };
  $("fileInput").addEventListener("change", (e) => pick(e.target.files));
  const drop = $("drop");
  ["dragover", "dragenter"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => pick(e.dataTransfer.files));

  const setJob = (id) => { jobId = id; history.replaceState(null, "", `#job=${encodeURIComponent(id)}`); };

  $("convertBtn").addEventListener("click", async () => {
    if (!files.length) return;
    $("convertBtn").disabled = true;
    ["resultCard", "errorCard", "approvalCard", "newBtn"].forEach((id) => $(id).classList.add("hidden"));
    $("saveStatus").classList.add("hidden");
    if (files.length === 1) {
      startTimer();
      $("progressCard").classList.remove("hidden");
      $("progFile").textContent = files[0].name;
      const fd = new FormData();
      fd.append("file", files[0]);
      const res = await api("/api/convert", { method: "POST", body: fd });
      if (!res.ok) { stopTimer(); showError(errText(res)); return; }
      setJob(res.body.job_id);
      loadJobs();
      poll();
      return;
    }
    // many PDFs: upload each, they join the queue and run one after another; follow them in "Jobs"
    $("progressCard").classList.remove("hidden");
    const failed = [];
    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      $("progFile").textContent = `Uploading ${i + 1} of ${files.length}: ${f.name}`;
      $("progBar").style.width = `${Math.round(100 * i / files.length)}%`;
      $("progPct").textContent = `${Math.round(100 * i / files.length)}%`;
      $("progMsg").textContent = "Each PDF is queued as soon as it is uploaded.";
      const fd = new FormData();
      fd.append("file", f);
      const res = await api("/api/convert", { method: "POST", body: fd });
      if (!res.ok) failed.push(`${f.name}: ${errText(res)}`);
      if (i === 0) loadJobs();
    }
    $("progBar").style.width = "100%";
    $("progPct").textContent = "100%";
    $("progFile").textContent = `${files.length - failed.length} of ${files.length} PDFs queued`;
    $("progMsg").textContent = failed.length ? `Not queued: ${failed.join(" · ")}` : "Follow them below in Jobs; open any finished one to check and fix it.";
    $("convertBtn").disabled = false;
    $("newBtn").classList.remove("hidden");
    loadJobs();
    $("jobsCard").scrollIntoView({ behavior: "smooth" });
  });

  const showError = (msg) => {
    $("errorCard").classList.remove("hidden");
    $("errorMsg").textContent = msg;
    $("convertBtn").disabled = false;
    $("newBtn").classList.remove("hidden");
    stopTimer();
  };

  const poll = async () => {
    const res = await api(`/api/status/${jobId}`);
    if (!res.ok) { showError(res.status === 404 ? "This job no longer exists on the server. Upload the PDF again." : errText(res)); return; }
    const job = res.body;
    $("progressCard").classList.remove("hidden");
    $("progFile").textContent = job.filename || "";
    const p = job.progress || {};
    const pct = Math.round(p.percentage || 0);
    $("progBar").style.width = `${pct}%`;
    $("progPct").textContent = `${pct}%`;
    $("progMsg").textContent = p.message || "";
    if (job.status === "completed") { stopTimer(); render(job.result); $("convertBtn").disabled = !files.length; $("newBtn").classList.remove("hidden"); loadJobs(); return; }
    if (job.status === "needs_approval") { renderApproval(job.result); return; }
    if (job.status === "failed") { showError(job.error || "unknown error"); loadJobs(); return; }
    if (!timer) startTimer();
    setTimeout(poll, 1000);
  };

  const renderApproval = (res) => {
    $("approvalCard").classList.remove("hidden");
    $("approvalSamples").innerHTML = Array.from({ length: res.samples || 0 }, (_, i) =>
      `<img src="/api/sample/${jobId}/${i}" alt="page ${i + 1}">`).join("");
    $("approveBtn").onclick = async () => {
      $("approveBtn").disabled = true;
      const r = await api(`/api/approve/${jobId}`, { method: "POST" });
      if (!r.ok) { showError(errText(r)); return; }
      $("approvalCard").classList.add("hidden");
      poll();
    };
  };

  // ---- timer, engines, recent jobs, reset, delete -------------------------------------------------------------
  let timer = null;
  let t0 = 0;
  const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  const startTimer = () => {
    stopTimer();
    t0 = Date.now();
    $("progTime").textContent = "0:00";
    timer = setInterval(() => { $("progTime").textContent = fmt((Date.now() - t0) / 1000); }, 500);
  };
  const stopTimer = () => { if (timer) clearInterval(timer); timer = null; };

  const loadHealth = async () => {
    const r = await api("/api/health");
    const h = r.body || {};
    if (r.ok || h.version) {
      maxMb = h.max_upload_mb || 0;
      $("limits").textContent = `${maxMb ? `Up to ${maxMb} MiB each` : "No size limit"} · choose or drop as many PDFs as you like`;
    }
    const e = $("engines");
    e.className = `engines ${h.ok ? "ok" : "bad"}`;
    e.textContent = h.ok ? `Tesseract ${h.tesseract} · RapidOCR ready · ${h.workers} workers`
      : `Engine problem: ${[h.tesseract, h.rapidocr, h.detail].filter((x) => x && !/^\d/.test(x) && x !== "installed").join("; ") || "server not reachable"}`;
  };

  let jobsTimer = null;
  const statusText = (j) => j.status === "queued" ? `queued${j.position ? ` #${j.position}` : ""}`
    : j.status === "processing" ? `converting ${Math.round(j.progress || 0)}%` : (j.verdict || j.status);
  const loadJobs = async () => {
    const r = await api("/api/jobs");
    if (!r.ok) { $("jobsBody").innerHTML = `<tr><td colspan="7" class="err">${esc(errText(r))}</td></tr>`; return; }
    const jobs = r.body.jobs || [];
    const checked = new Set([...document.querySelectorAll("#jobsBody input[data-pick]:checked")].map((b) => b.dataset.pick));
    $("jobsBody").innerHTML = jobs.length ? jobs.map((j) =>
      `<tr${j.job_id === jobId ? ' class="current"' : ""}>` +
      `<td><input type="checkbox" data-pick="${esc(j.job_id)}"${j.status !== "completed" ? " disabled" : ""}${checked.has(j.job_id) ? " checked" : ""}></td>` +
      `<td>${esc(j.filename)}</td>` +
      `<td><span class="tag ${j.verdict === "VERIFIED" ? "ok" : (j.status === "failed" ? "bad" : (j.status === "processing" ? "run" : ""))}">${esc(statusText(j))}</span></td>` +
      `<td>${esc(j.rows ?? "-")}</td><td>${esc(j.yellow_cells ?? "-")}</td><td>${esc(j.human_edits ?? "-")}</td>` +
      `<td class="right"><button class="ghost" data-open="${esc(j.job_id)}">Open</button> ` +
      `<button class="ghost danger" data-del="${esc(j.job_id)}"${["queued", "processing"].includes(j.status) ? " disabled" : ""}>Delete</button></td></tr>`).join("")
      : '<tr><td colspan="7" class="muted">No jobs yet.</td></tr>';
    $("jobsBody").querySelectorAll("[data-open]").forEach((b) => { b.onclick = () => openJob(b.dataset.open); });
    $("jobsBody").querySelectorAll("[data-del]").forEach((b) => { b.onclick = () => deleteJob(b.dataset.del); });
    const busy = jobs.filter((j) => ["queued", "processing"].includes(j.status)).length;
    const done = jobs.filter((j) => j.status === "completed").length;
    $("jobsSummary").textContent = `${jobs.length} jobs · ${done} finished${busy ? ` · ${busy} waiting or converting` : ""}`;
    clearTimeout(jobsTimer);
    if (busy) jobsTimer = setTimeout(loadJobs, 2000);      // live queue while anything is running
  };
  $("jobsAll").onclick = () => {
    const boxes = [...document.querySelectorAll("#jobsBody input[data-pick]:not(:disabled)")];
    const on = boxes.some((b) => !b.checked);
    boxes.forEach((b) => { b.checked = on; });
  };
  $("jobsZip").onclick = async () => {
    const ids = [...document.querySelectorAll("#jobsBody input[data-pick]:checked")].map((b) => b.dataset.pick);
    if (!ids.length) { alert("Tick the finished jobs to download (or press Select all finished)."); return; }
    let r;
    try { r = await fetch(`/api/download-zip?ids=${encodeURIComponent(ids.join(","))}`, { cache: "no-store" }); } catch (e) { alert(`Download failed: ${e.message}`); return; }
    if (!r.ok) { const t = await r.text(); let d = t; try { d = JSON.parse(t).detail || t; } catch (e) { /* text */ } alert(`Download failed: ${d}`); return; }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(await r.blob());
    a.download = "voters_workbooks.zip";
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  };
  $("jobsRefresh").onclick = loadJobs;

  const reset = () => {
    stopTimer();
    files = [];
    $("convertBtn").textContent = "Convert to Excel";
    jobId = null;
    history.replaceState(null, "", location.pathname);
    ["resultCard", "errorCard", "approvalCard", "progressCard", "newBtn", "saveStatus"].forEach((id) => $(id).classList.add("hidden"));
    $("fileInput").value = "";
    $("dropText").textContent = "Drop roll PDFs here or click to choose (one or many)";
    $("convertBtn").disabled = true;
    $("rowQuery").value = "";
    $("rowResults").innerHTML = "";
    window.scrollTo(0, 0);
  };
  $("newBtn").onclick = reset;

  const openJob = (id) => {
    reset();
    setJob(id);
    poll();
  };

  const deleteJob = async (id) => {
    if (!confirm("Delete this job? The uploaded PDF, the workbook, the card images and all human edits are removed from this computer. This cannot be undone.")) return;
    const r = await api(`/api/job/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (!r.ok) { alert(`Not deleted: ${errText(r)}`); return; }
    if (id === jobId) reset();
    loadJobs();
  };
  $("deleteBtn").onclick = () => jobId && deleteJob(jobId);

  // ---- editing ---------------------------------------------------------------------------------------------
  const status = (text, kind, retry) => {
    const s = $("saveStatus");
    s.className = `savestatus ${kind}`;
    s.innerHTML = esc(text) + (retry ? ' <button id="retryBtn">Retry writing the workbook</button>' : "");
    s.classList.remove("hidden");
    if (retry) $("retryBtn").onclick = retryWrite;
  };

  const afterSave = (body) => {
    render(body.result);
    if (body.workbook_written) status(`✓ ${body.message}`, "ok");
    else status(`Saved ✓, but the workbook was not rewritten: ${body.message}`, "warn", true);
    if ($("rowQuery").value.trim()) findRows();
  };

  const retryWrite = async () => {
    status("Writing the workbook...", "muted");
    const r = await api(`/api/rewrite/${jobId}`, { method: "POST" });
    if (!r.ok) { status(`Not written: ${errText(r)}`, "err", true); return; }
    afterSave(r.body);
  };

  // one input per column; the select says whether the value is typed, not printed on the card, or unreadable
  const field = (col, value, reason, redReason) =>
    `<label class="field${reason ? " yellow" : (redReason ? " red" : "")}"><b>${esc(col)}</b>${reason ? ` <span class="muted">${esc(reason)}</span>` : ""}` +
    `${redReason ? ` <span class="muted">deleted voter, not needed: ${esc(redReason)}</span>` : ""}` +
    `<span class="pair"><input class="y" data-col="${esc(col)}" data-orig="${esc(value)}" value="${esc(value)}" placeholder="type what the card shows">` +
    `<select data-col="${esc(col)}"><option value="value">as typed</option>${reason ? '<option value="confirm">shown value is correct</option>' : ""}` +
    `<option value="blank">card prints nothing</option>` +
    `<option value="unreadable">unreadable</option></select></span></label>`;

  const editorBox = (page, card, head, fields) =>
    `<div class="u" data-page="${page}" data-card="${card}"><img loading="lazy" src="/api/card-image/${jobId}/${page}/${card}" alt="card image">` +
    `<div class="fix"><div class="muted">${head}</div>${fields}` +
    `<div class="row"><button class="save">Save</button><span class="msg muted"></span></div></div></div>`;

  const wire = (container) => container.querySelectorAll(".u").forEach((box) => {
    box.querySelector("button.save").onclick = () => saveCard(box);
  });

  const saveCard = async (box) => {
    const msg = box.querySelector(".msg");
    const edits = [];
    box.querySelectorAll("input[data-col]").forEach((inp) => {
      const choice = box.querySelector(`select[data-col="${CSS.escape(inp.dataset.col)}"]`).value;
      const mark = choice === "confirm" ? "value" : choice;
      const value = inp.value.trim();
      if (choice !== "value" || value !== inp.dataset.orig) {
        edits.push({ page: +box.dataset.page, card: +box.dataset.card, column: inp.dataset.col, value: mark === "blank" ? "" : value, mark });
      }
    });
    if (!edits.length) { msg.textContent = "Change a value (or choose 'card prints nothing' / 'unreadable'), then save."; msg.className = "msg err"; return; }
    const btn = box.querySelector("button.save");
    btn.disabled = true;
    msg.textContent = "Saving and re-checking...";
    msg.className = "msg muted";
    const r = await api(`/api/edit/${jobId}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ edits }) });
    btn.disabled = false;
    if (!r.ok) {
      msg.textContent = `Not saved: ${errText(r)}`;
      msg.className = "msg err";
      status(`Not saved: ${errText(r)}`, "err");
      return;
    }
    afterSave(r.body);
  };

  const findRows = async () => {
    const q = $("rowQuery").value.trim();
    if (!q) return;
    const r = await api(`/api/rows/${jobId}?q=${encodeURIComponent(q)}`);
    if (!r.ok) { $("rowResults").innerHTML = `<p class="msg err">${esc(errText(r))}</p>`; return; }
    const rows = r.body.rows;
    $("rowResults").innerHTML = rows.length ? rows.map((row) => editorBox(row.page, row.card,
      `Excel row ${row.row} · page ${row.page} card ${row.card}${row.human_edited.length ? ` · human-edited: ${esc(row.human_edited.join(", "))}` : ""}`,
      COLUMNS.map((c) => field(c, row.values[c], row.yellow[c], (row.red || {})[c])).join(""))).join("") : '<p class="muted">No row matches.</p>';
    wire($("rowResults"));
  };
  $("rowFind").onclick = findRows;
  $("rowQuery").addEventListener("keydown", (e) => { if (e.key === "Enter") findRows(); });

  $("downloadBtn").onclick = async () => {
    let r;
    try { r = await fetch(`/api/download/${jobId}`, { cache: "no-store" }); } catch (e) { status(`Download failed: ${e.message}`, "err"); return; }
    if (!r.ok) {
      const text = await r.text();
      let detail = text;
      try { detail = JSON.parse(text).detail || text; } catch (e) { /* plain text */ }
      status(`Download failed: ${detail}`, "err", r.status === 409);
      return;
    }
    const blob = await r.blob();
    const name = decodeURIComponent(((r.headers.get("content-disposition") || "").match(/filename\*?=(?:UTF-8'')?"?([^";]+)/i) || [])[1] || "voters.xlsx");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  };

  const render = (res) => {
    $("resultCard").classList.remove("hidden");
    const v = $("verdict");
    v.textContent = res.verdict;
    v.className = `verdict ${res.verdict === "VERIFIED" ? "ok" : "bad"}`;
    $("resultFile").textContent = `${res.output_name}${(res.timings_s || {}).total ? ` · ${res.timings_s.total}s` : ""}`;
    if (res.workbook_stale) status("The last save could not rewrite the workbook (it was open in another program). Close it, then retry.", "warn", true);
    const stats = [
      ["Rows", res.rows], ["Active", res.active], ["Deleted", res.deleted],
      ["Active M / F / TG", `${res.active_male} / ${res.active_female} / ${res.active_third}`],
      ["Blank Father Name on Father cards", res.blank_father_on_father_cards], ["Yellow cells", res.yellow_cells], ["Red cells on deleted voters (not needed)", res.deleted_red_cells ?? 0],
      ["Cleared by the agent", (res.agent || {}).cleared ?? "-"], ["Human-edited cells", res.human_edits ?? 0],
    ];
    $("stats").innerHTML = stats.map(([k, val]) => `<div><span>${esc(k)}</span><b>${esc(val)}</b></div>`).join("");
    $("checksBody").innerHTML = (res.checks || []).map((c) =>
      `<tr><td>${esc(c.check)}</td><td>${esc(c.expected)}</td><td>${esc(c.extracted)}</td>` +
      `<td class="${c.result === "PASS" ? "pass" : (c.result === "FAIL" ? "fail" : "")}">${esc(c.result)}</td><td>${esc(c.note)}</td></tr>`).join("");
    lastResult = res;
    const perCol = {};
    res.unresolved.forEach((u) => { perCol[u.column] = (perCol[u.column] || 0) + 1; });
    const sel = $("yellowFilter");
    const want = perCol[sel.value] ? sel.value : "";
    sel.innerHTML = '<option value="">all columns</option>' + COLUMNS.filter((c) => perCol[c]).map((c) =>
      `<option value="${esc(c)}"${c === want ? " selected" : ""}>${esc(c)} (${perCol[c]})</option>`).join("");
    $("yellowChips").innerHTML = COLUMNS.filter((c) => perCol[c]).map((c) =>
      `<button class="chip${c === want ? " on" : ""}" data-col="${esc(c)}">${esc(c)} <b>${perCol[c]}</b></button>`).join("");
    $("yellowChips").querySelectorAll(".chip").forEach((b) => {
      b.onclick = () => { sel.value = sel.value === b.dataset.col ? "" : b.dataset.col; render(lastResult); };
    });
    const shown = want ? res.unresolved.filter((u) => u.column === want) : res.unresolved;
    $("unresolvedTitle").textContent = `Yellow cells (${res.unresolved.length})`;
    const byCard = new Map();
    shown.forEach((u) => {
      const k = `${u.page}_${u.card}`;
      if (!byCard.has(k)) byCard.set(k, { ...u, items: [] });
      byCard.get(k).items.push(u);
    });
    $("unresolved").innerHTML = [...byCard.values()].slice(0, 300).map((g) => editorBox(g.page, g.card,
      `Excel row ${g.row} · serial ${esc(g.serial || "?")} · page ${g.page} card ${g.card} · ${esc(g.status)}`,
      g.items.map((u) => field(u.column, u.value, u.reason)).join(""))).join("") +
      (byCard.size > 300 ? `<p class="muted">… ${byCard.size - 300} more cards: find them with "Edit any row" or in the Check sheet.</p>` : "");
    wire($("unresolved"));
  };

  // back to the same job after a reload or a server restart
  $("yellowFilter").onchange = () => lastResult && render(lastResult);
  loadHealth();
  loadJobs();
  const m = location.hash.match(/job=([A-Za-z0-9_-]+)/);
  if (m) { jobId = decodeURIComponent(m[1]); poll(); }
})();
