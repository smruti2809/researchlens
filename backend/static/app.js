/* ResearchLens web frontend.
 *
 * A single page that calls the same API as Swagger (/docs). It changes no
 * backend logic, so every result here matches the API and the evaluation.
 *
 * Security: text from papers (titles, passages, evidence) is never put into
 * the page as HTML. Every value goes in through textContent, so a PDF that
 * contains HTML or script cannot run code in this page. The login token is
 * kept for this browser tab only (sessionStorage) and expires after 60 min.
 */
"use strict";

// ---------------------------------------------------------------- helpers

const $ = (sel) => document.querySelector(sel);

/** Build an element. Strings become text nodes, never HTML. */
function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "style") node.setAttribute("style", value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function svgEl(tag, attrs = {}, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  for (const c of children.flat()) if (c != null) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return node;
}

function setContent(target, ...children) {
  const node = typeof target === "string" ? $(target) : target;
  node.replaceChildren(...children.flat(Infinity).filter((c) => c != null && c !== false));
}

function toast(message) {
  const t = $("#toast");
  t.textContent = message;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, 4000);
}

const asList = (v) => (Array.isArray(v) ? v : v ? String(v).split(/;|\n/).map((x) => x.trim()).filter(Boolean) : []);

/** Download rows as a CSV that opens cleanly in Excel. A cell that starts
 *  with = + - @ (or a tab / carriage return) gets a leading apostrophe, so a
 *  formula planted in a PDF cannot run when the file is opened (CSV injection). */
function downloadCsv(filename, header, rows) {
  const cell = (v) => {
    let t = Array.isArray(v) ? v.join("; ") : v === null || v === undefined ? "" : String(v);
    if (/^[=+\-@\t\r]/.test(t)) t = "'" + t;
    return `"${t.replace(/"/g, '""')}"`;
  };
  const text = [header, ...rows].map((r) => r.map(cell).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob(["\ufeff" + text], { type: "text/csv;charset=utf-8" }));
  const a = h("a", { href: url, download: filename });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
  toast(`Downloaded ${filename}`);
}

const stamp = () => new Date().toISOString().slice(0, 10);

const loading = (text) => h("p", { class: "muted" }, h("span", { class: "spinner" }), text);
const pct = (x) => `${Math.round(x * 100)}%`;

// ---------------------------------------------------------------- session

const store = {
  get(k) { try { return sessionStorage.getItem(k); } catch { return store.mem[k] || null; } },
  set(k, v) { try { sessionStorage.setItem(k, v); } catch { store.mem[k] = v; } },
  del(k) { try { sessionStorage.removeItem(k); } catch { delete store.mem[k]; } },
  mem: {},
};

const state = { token: null, user: null, papers: {} };

function tokenExpiry(token) {
  try {
    const payload = JSON.parse(atob(token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/")));
    return payload.exp ? new Date(payload.exp * 1000) : null;
  } catch { return null; }
}

class ApiError extends Error {
  constructor(status, detail) { super(detail); this.status = status; }
}

async function api(path, { method = "GET", body, form, file } = {}) {
  const headers = {};
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  let payload;
  if (form) { payload = new URLSearchParams(form); }
  else if (file) { payload = new FormData(); payload.append("file", file); }
  else if (body !== undefined) { headers["Content-Type"] = "application/json"; payload = JSON.stringify(body); }
  const res = await fetch(path, { method, headers, body: payload });
  let data = null;
  try { data = await res.json(); } catch { /* empty body */ }
  if (res.status === 401 && state.token) {
    logout("Your session ended (logins last 60 minutes). Please log in again.");
    throw new ApiError(401, "Session ended");
  }
  if (!res.ok) {
    let detail = data && data.detail;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
    throw new ApiError(res.status, detail || `Request failed (${res.status})`);
  }
  return data;
}

function showError(target, err) {
  setContent(target, h("p", { class: "status-line err" }, err.message || String(err)));
}

// ---------------------------------------------------------------- login

async function login(username, password) {
  const data = await api("/auth/login", { method: "POST", form: { username, password } });
  state.token = data.access_token;
  store.set("rl_token", state.token);
  await enterApp();
}

function logout(message) {
  state.token = null;
  state.user = null;
  store.del("rl_token");
  $("#app-view").hidden = true;
  $("#login-view").hidden = false;
  const msg = $("#login-msg");
  msg.className = "msg";
  msg.textContent = message || "";
}

async function enterApp() {
  state.user = await api("/auth/me");
  $("#login-view").hidden = true;
  $("#app-view").hidden = false;
  const exp = tokenExpiry(state.token);
  $("#who-name").textContent = state.user.username + (exp ? ` (until ${exp.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })})` : "");
  await loadPapers();
  showTab("ask");
}

function initLogin() {
  $("#login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("#login-btn");
    btn.disabled = true;
    $("#login-msg").textContent = "";
    try { await login($("#login-user").value.trim(), $("#login-pass").value); }
    catch (err) { $("#login-msg").className = "msg"; $("#login-msg").textContent = err.message; }
    finally { btn.disabled = false; }
  });
  $("#register-btn").addEventListener("click", async () => {
    const username = $("#login-user").value.trim();
    const password = $("#login-pass").value;
    const msg = $("#login-msg");
    if (!username || !password) { msg.className = "msg"; msg.textContent = "Type a username and a password (at least 8 characters) first."; return; }
    try {
      await api("/auth/register", { method: "POST", body: { username, password } });
      msg.className = "msg ok";
      msg.textContent = "Account created. Logging in...";
      await login(username, password);
    } catch (err) { msg.className = "msg"; msg.textContent = err.message; }
  });
  $("#logout-btn").addEventListener("click", () => logout("Logged out."));
}

// ---------------------------------------------------------------- tabs

const tabLoaders = {};

function showTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((s) => { s.hidden = s.id !== `tab-${name}`; });
  if (tabLoaders[name] && !tabLoaders[name].done) { tabLoaders[name].done = true; tabLoaders[name](); }
}

// ---------------------------------------------------------------- papers

const fieldsOf = (p) => (p && p.fields) || {};
const titleOf = (pid) => {
  const p = state.papers[pid];
  return (p && (fieldsOf(p).title || p.filename)) || "Unknown paper";
};

async function loadPapers() {
  state.papers = await api("/papers");
  const n = Object.keys(state.papers).length;
  $("#who-papers").textContent = `${n} paper${n === 1 ? "" : "s"}`;
  const counts = new Map();
  Object.values(state.papers).forEach((p) => (fieldsOf(p).methods || []).forEach((m) => counts.set(m, (counts.get(m) || 0) + 1)));
  const picker = $("#compare-method");
  const current = picker.value;
  const names = [...counts.keys()].sort((a, b) => a.localeCompare(b));
  setContent(picker, [h("option", { value: "" }, names.length ? "Choose a method" : "Upload papers first"),
    ...names.map((m) => h("option", { value: m }, `${m} (${counts.get(m)})`))]);
  if (counts.has(current)) picker.value = current;
  renderPapers();
}

function renderPapers() {
  const query = $("#paper-filter").value.trim().toLowerCase();
  const rows = Object.values(state.papers)
    .filter((p) => {
      if (!query) return true;
      const f = fieldsOf(p);
      return [f.title, p.filename, ...(f.methods || []), ...(f.datasets || [])].join(" ").toLowerCase().includes(query);
    })
    .sort((a, b) => (fieldsOf(b).year || 0) - (fieldsOf(a).year || 0));
  if (!Object.keys(state.papers).length) {
    setContent("#papers-list", h("div", { class: "empty" }, "No papers yet. Upload PDFs to begin."));
    return;
  }
  setContent("#papers-list", h("div", { class: "table-wrap" }, h("table", {},
    h("thead", {}, h("tr", {}, h("th", {}, "Year"), h("th", {}, "Paper"), h("th", {}, "Methods, datasets, tasks"), h("th", {}, ""))),
    h("tbody", {}, rows.map((p) => {
      const f = fieldsOf(p);
      const summaryRow = h("tr", { class: "summary-row", hidden: true }, h("td", {}), h("td", { colspan: "3" }, paperSummary(f)));
      const caret = h("span", { class: "caret" }, "summary ▸");
      const toggle = h("button", { class: "title-btn", type: "button", "aria-expanded": "false" }, f.title || p.filename, caret);
      toggle.addEventListener("click", () => {
        summaryRow.hidden = !summaryRow.hidden;
        caret.textContent = summaryRow.hidden ? "summary ▸" : "summary ▾";
        toggle.setAttribute("aria-expanded", String(!summaryRow.hidden));
      });
      return [h("tr", {},
        h("td", { class: "num" }, f.year || "–"),
        h("td", {}, toggle, h("div", { class: "muted" }, p.filename)),
        h("td", {}, h("div", { class: "chips" },
          (f.methods || []).slice(0, 6).map((m) => h("span", { class: "chip method" }, m)),
          (f.datasets || []).slice(0, 4).map((d) => h("span", { class: "chip dataset" }, d)),
          (f.tasks || []).slice(0, 3).map((t) => h("span", { class: "chip task" }, t)))),
        h("td", {}, deleteButton(p))), summaryRow];
    })))));
}

/** One paper's structured summary, from the fields extracted at upload. */
function paperSummary(f) {
  const items = [
    ["Problem", f.problem ? h("span", {}, f.problem) : null],
    ["Methods", asList(f.methods).length ? h("div", { class: "chips" }, asList(f.methods).map((m) => h("span", { class: "chip method" }, m))) : null],
    ["Datasets", asList(f.datasets).length ? h("div", { class: "chips" }, asList(f.datasets).map((d) => h("span", { class: "chip dataset" }, d))) : null],
    ["Tasks", asList(f.tasks).length ? h("div", { class: "chips" }, asList(f.tasks).map((t) => h("span", { class: "chip task" }, t))) : null],
    ["Results", asList(f.results).length ? h("ul", {}, asList(f.results).map((r) => h("li", {}, r))) : null],
    ["Limitations", asList(f.limitations).length ? h("ul", {}, asList(f.limitations).map((r) => h("li", {}, r))) : null],
    ["Future work", asList(f.future_work).length ? h("ul", {}, asList(f.future_work).map((r) => h("li", {}, r))) : null],
  ].filter(([, v]) => v);
  if (!items.length) return h("p", { class: "muted" }, "Nothing extracted for this paper.");
  return h("dl", { class: "summary" }, items.map(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]));
}

function exportPapers() {
  const papers = Object.values(state.papers).sort((a, b) => (fieldsOf(a).year || 0) - (fieldsOf(b).year || 0));
  if (!papers.length) { toast("No papers to export."); return; }
  downloadCsv(`researchlens-literature-table-${stamp()}.csv`,
    ["Year", "Title", "File", "Problem", "Methods", "Datasets", "Tasks", "Metrics", "Results", "Limitations", "Future work"],
    papers.map((p) => {
      const f = fieldsOf(p);
      return [f.year || "", f.title || "", p.filename, f.problem || "", asList(f.methods), asList(f.datasets), asList(f.tasks),
        asList(f.metrics), asList(f.results), asList(f.limitations), asList(f.future_work)];
    }));
}

function deleteButton(paper) {
  const btn = h("button", { class: "small danger" }, "Delete");
  btn.addEventListener("click", async () => {
    if (btn.dataset.armed !== "1") {           // second click confirms (no browser pop-up)
      btn.dataset.armed = "1";
      btn.textContent = "Click again to delete";
      setTimeout(() => { btn.dataset.armed = ""; btn.textContent = "Delete"; }, 4000);
      return;
    }
    btn.disabled = true;
    try {
      await api(`/papers/${encodeURIComponent(paper.paper_id)}`, { method: "DELETE" });
      toast("Paper deleted.");
      await loadPapers();
    } catch (err) { toast(err.message); btn.disabled = false; }
  });
  return btn;
}

function initPapers() {
  $("#paper-filter").addEventListener("input", renderPapers);
  $("#papers-export").addEventListener("click", exportPapers);
  $("#upload-input").addEventListener("change", async (e) => {
    const files = [...e.target.files];
    e.target.value = "";
    const status = $("#upload-status");
    status.replaceChildren();
    for (const file of files) {
      const line = h("p", { class: "status-line" }, h("span", { class: "spinner" }), `Uploading ${file.name}...`);
      status.append(line);
      try {
        const res = await api("/upload", { method: "POST", file });
        const f = res.structured_fields || {};
        setContent(line, `✓ ${file.name}: ${f.title || "processed"} (${res.processing.pages} pages, ${res.processing.chunks_created} passages)`);
        line.className = "status-line ok";
      } catch (err) {
        setContent(line, `✗ ${file.name}: ${err.message}`);
        line.className = "status-line err";
      }
    }
    await loadPapers();
    tabLoaders.trends.done = false;
  });
}

// ---------------------------------------------------------------- ask

const EXAMPLES = [
  "Which layer does Mask R-CNN introduce to fix the misalignment of RoIPool?",
  "What learning rate was used to train GPT-3?",
];

function renderAnswerText(answer, onCite) {
  // Split "[S1]" markers into buttons; everything else stays plain text.
  const parts = String(answer).split(/(\[S\d+\])/g);
  return h("p", { class: "answer-text" }, parts.map((part) => {
    const m = /^\[(S\d+)\]$/.exec(part);
    return m ? h("button", { class: "cite", type: "button", onclick: () => onCite(m[1]) }, m[1]) : part;
  }));
}

const NO_ANSWER = "The uploaded papers do not answer this question.";

function renderAnswer(res) {
  const refused = res.mode === "none" || String(res.answer).trim() === NO_ANSWER;
  const sourceNodes = {};
  const sources = (res.sources || []).map((s) => {
    const cited = (res.citations || []).includes(s.ref);
    const short = s.text.length > 280 ? s.text.slice(0, 280) + "… " : s.text;
    const body = h("p", {}, short);
    if (short !== s.text) {
      const more = h("button", { class: "link small", type: "button" }, "more");
      more.addEventListener("click", () => { body.textContent = s.text; });
      body.append(more);
    }
    const node = h("div", { class: "source", id: `src-${s.ref}` },
      h("div", { class: "src-head" }, h("b", {}, s.ref), titleOf(s.paper_id),
        cited ? h("span", { class: "badge good", style: "margin-left:8px" }, "cited") : null,
        (s.injection_flags || []).length ? h("span", { class: "badge warn", style: "margin-left:8px" }, "cleaned") : null),
      body);
    sourceNodes[s.ref] = node;
    return node;
  });
  const flash = (ref) => {
    const node = sourceNodes[ref];
    if (!node) return;
    node.scrollIntoView({ behavior: "smooth", block: "center" });
    node.classList.add("flash");
    setTimeout(() => node.classList.remove("flash"), 1500);
  };
  const sec = res.security || {};
  return [
    h("div", { class: `card ${refused ? "refused" : "answer"}` },
      h("div", {},
        refused ? h("span", { class: "badge warn" }, "Not in your papers")
          : res.grounded ? h("span", { class: "badge good" }, "Cited") : h("span", { class: "badge warn" }, "Unverified"),
        refused ? null : null,
        sec.chunks_sanitised ? h("span", { class: "badge warn" }, `${sec.chunks_sanitised} cleaned`) : null),
      renderAnswerText(res.answer, flash),
      refused ? null : citedPapersLine(res),
      null),
    sources.length ? h("h3", { class: "spaced" }, refused ? "Closest passages" : "Sources") : null,
    sources,
  ];
}

/** "From: <paper>, <paper>" for the papers the answer actually cites. */
function citedPapersLine(res) {
  const cited = new Set(res.citations || []);
  const seen = new Set();
  const titles = [];
  for (const src of res.sources || []) {
    if (cited.has(src.ref) && !seen.has(src.paper_id)) { seen.add(src.paper_id); titles.push(titleOf(src.paper_id)); }
  }
  if (!titles.length) return null;
  return h("p", { class: "from-line" }, h("b", {}, "From: "), titles.join(" · "));
}

function initAsk() {
  setContent("#ask-examples", EXAMPLES.map((q) => h("button", { type: "button", onclick: () => { $("#ask-q").value = q; $("#ask-form").requestSubmit(); } }, q)));
  $("#ask-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = $("#ask-q").value.trim();
    const btn = $("#ask-btn");
    btn.disabled = true;
    setContent("#ask-result", loading("Searching..."));
    try {
      const res = await api("/query", { method: "POST", body: { question } });
      // Papers uploaded elsewhere (bulk upload, another tab) are not in the
      // list loaded at login: refresh it so every source shows its title.
      if ((res.sources || []).some((src) => !state.papers[src.paper_id])) await loadPapers();
      setContent("#ask-result", renderAnswer(res));
    }
    catch (err) { showError("#ask-result", err); }
    finally { btn.disabled = false; }
  });
}

// ---------------------------------------------------------------- compare

function initCompare() {
  $("#compare-method").addEventListener("change", () => {
    if ($("#compare-method").value) $("#compare-form").requestSubmit();
  });
  $("#compare-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const method = $("#compare-method").value.trim();
    if (!method) return;
    setContent("#compare-result", loading("Comparing..."));
    try {
      const res = await api(`/compare?method=${encodeURIComponent(method)}`);
      if (!res.rows.length) { setContent("#compare-result", h("div", { class: "empty" }, `No paper uses "${method}".`)); return; }
      const exportBtn = h("button", { class: "small", type: "button" }, "Export");
      exportBtn.addEventListener("click", () => downloadCsv(`researchlens-compare-${res.method.replace(/[^\w-]+/g, "_")}-${stamp()}.csv`,
        ["Year", "Title", "File", "Datasets", "Results", "Limitations"],
        res.rows.map((r) => [r.year || "", r.title || "", r.filename || "", r.datasets || [], r.results || [], r.limitations || []])));
      setContent("#compare-result", h("div", { class: "result-head" }, h("p", { class: "muted" }, `${res.papers} paper(s) use ${res.method}.`), exportBtn),
        h("div", { class: "table-wrap" }, h("table", {},
          h("thead", {}, h("tr", {}, ["Year", "Paper", "Datasets", "Results", "Limitations"].map((c) => h("th", {}, c)))),
          h("tbody", {}, res.rows.map((r) => h("tr", {},
            h("td", { class: "num" }, r.year || "–"),
            h("td", {}, h("b", {}, r.title || r.filename)),
            h("td", {}, h("div", { class: "chips" }, (r.datasets || []).map((d) => h("span", { class: "chip dataset" }, d)))),
            h("td", {}, (r.results || []).slice(0, 2).map((x) => h("div", {}, x))),
            h("td", {}, (r.limitations || []).slice(0, 1).map((x) => h("div", { class: "muted" }, x)))))))));
    } catch (err) { showError("#compare-result", err); }
  });
  $("#contra-btn").addEventListener("click", async () => {
    setContent("#contra-result", loading("Checking..."));
    try {
      const res = await api("/contradictions");
      if (!res.flags.length) { setContent("#contra-result", h("div", { class: "empty" }, "No conflicting numbers found.")); return; }
      setContent("#contra-result", res.flags.map((f) => h("div", { class: "card" },
        h("h3", {}, `${f.method} on ${f.dataset}: ${f.spread_points} points apart`),
        h("p", { class: "muted" }, f.note),
        (f.papers || []).map((p) => h("div", { class: "evidence" }, (p.results || []).join(" "), h("small", {}, titleOf(p.paper_id)))))));
    } catch (err) { showError("#contra-result", err); }
  });
}

// ---------------------------------------------------------------- gaps

function scoreCell(label, value, total = false) {
  return h("div", { class: `score${total ? " total" : ""}` },
    h("span", {}, label), h("b", {}, ` ${value.toFixed(2)}`),
    h("div", { class: "bar" }, h("i", { style: `width:${Math.min(100, value * 100)}%` })));
}

function renderGap(gap, rank) {
  const a = gap.concept_a, b = gap.concept_b, s = gap.scores;
  return h("div", { class: "card gap" },
    h("span", { class: "rank" }, `#${rank}`),
    h("div", { class: "pair" }, a.name, h("span", { class: "type" }, a.type), "  +  ", b.name, h("span", { class: "type" }, b.type)),
    gap.also_with && gap.also_with.length
      ? h("div", { class: "chips" }, h("span", { class: "muted", style: "font-size:13px" }, "Also:"), gap.also_with.map((o) => h("span", { class: "chip" }, o.name)))
      : null,
    h("p", { class: "muted", style: "margin:8px 0 0" }, `Together in ${gap.observed_papers} paper(s) · ${gap.expected_papers} expected`),
    h("div", { class: "scores" },
      scoreCell("Score S", s.total_S, true), scoreCell("Novelty N", s.novelty_N),
      scoreCell("Limitations L", s.limitations_L), scoreCell("Future work F", s.future_work_F), scoreCell("Trend T", s.trend_T)),
    (gap.evidence || []).map((ev) => h("div", { class: "evidence" }, `“${ev.text}”`,
      h("small", {}, `${titleOf(ev.paper_id)} · ${ev.field.replace("_", " ")}`))),
    h("details", {}, h("summary", {}, "Why"), h("ul", { class: "reasons" }, (gap.reasons || []).map((r) => h("li", {}, r)))));
}

function initGaps() {
  $("#gaps-btn").addEventListener("click", async () => {
    const btn = $("#gaps-btn");
    btn.disabled = true;
    const semantic = $("#gaps-semantic").checked;
    setContent("#gaps-result", loading("Finding gaps..."));
    try {
      await loadPapers();
      const [res, base] = await Promise.all([
        api(`/gaps?semantic=${semantic}`),
        api("/gaps/baseline").catch(() => null),
      ]);
      const g = res.graph;
      const stats = h("div", { class: "stats" },
        h("div", { class: "stat" }, h("b", {}, res.papers), h("span", {}, "papers")),
        h("div", { class: "stat" }, h("b", {}, g.concepts), h("span", {}, "concepts")),
        h("div", { class: "stat" }, h("b", {}, base ? base.flagged.length : "–"), h("span", {}, "old method")),
        h("div", { class: "stat" }, h("b", {}, res.candidates.length), h("span", {}, "our gaps")));
      const funnel = h("details", {}, h("summary", {}, `How ${g.candidates} pairs became ${res.candidates.length}`),
        h("ul", { class: "reasons" },
          h("li", {}, `${g.excluded_above_beta} studied together too often (above β)`),
          h("li", {}, `${g.excluded_low_support} involve a concept found in fewer than ${g.min_concept_papers} papers`),
          h("li", {}, `${g.excluded_umbrella} involve umbrella concepts: ${(g.umbrella_concepts || []).join(", ") || "none"}`),
          h("li", {}, `${g.excluded_not_meaningful} impossible or alternative pairs`),
          h("li", {}, `${g.excluded_not_novel} not rarer than chance`),
          g.merged_shared_evidence ? h("li", {}, `${g.merged_shared_evidence} merged because they share the same evidence`) : null));
      const warnings = (res.warnings || []).map((w) => h("p", { class: "status-line err" }, w));
      const exportBtn = h("button", { class: "small", type: "button" }, "Export gaps");
      exportBtn.addEventListener("click", () => downloadCsv(`researchlens-gaps-${stamp()}.csv`,
        ["Rank", "Concept A", "Type A", "Concept B", "Type B", "Also covers", "Papers together", "Expected by chance",
         "Score S", "Novelty N", "Limitations L", "Future work F", "Trend T", "Evidence", "Evidence paper", "Reasons"],
        res.candidates.map((gp, i) => [i + 1, gp.concept_a.name, gp.concept_a.type, gp.concept_b.name, gp.concept_b.type,
          (gp.also_with || []).map((o) => o.name), gp.observed_papers, gp.expected_papers,
          gp.scores.total_S, gp.scores.novelty_N, gp.scores.limitations_L, gp.scores.future_work_F, gp.scores.trend_T,
          (gp.evidence || []).map((e) => e.text), (gp.evidence || []).map((e) => titleOf(e.paper_id)), gp.reasons || []])));
      setContent("#gaps-result", stats, h("div", { class: "result-head" }, funnel, res.candidates.length ? exportBtn : null), warnings,
        res.candidates.length ? res.candidates.map((gap, i) => renderGap(gap, i + 1)) : h("div", { class: "empty" }, "No gap candidates with these settings."));
    } catch (err) { showError("#gaps-result", err); }
    finally { btn.disabled = false; }
  });
}

// ---------------------------------------------------------------- trends

function barChart(items, { title, color = "#9f1c33", format = (v) => v }) {
  // Horizontal bars, values on the bars; labels from the data, as text nodes.
  const rowH = 26, left = 140, width = 240, top = 32;
  const max = Math.max(...items.map((i) => Math.abs(i.value)), 1e-9);
  const height = top + items.length * rowH + 10;
  return h("div", { class: "chart" }, svgEl("svg", { viewBox: `0 0 ${left + width + 70} ${height}`, role: "img", "aria-label": title },
    svgEl("text", { x: 0, y: 16, "font-size": 15, "font-weight": 600, fill: "#1f1f1f" }, title),
    items.map((it, i) => {
      const y = top + i * rowH;
      const w = Math.max(2, (Math.abs(it.value) / max) * width);
      return svgEl("g", {},
        svgEl("text", { x: left - 8, y: y + 15, "font-size": 13, "text-anchor": "end", fill: "#444" }, it.label),
        svgEl("rect", { x: left, y: y + 3, width: w, height: 16, rx: 3, fill: color },
          svgEl("title", {}, `${it.label}: ${format(it.value)}`)),
        svgEl("text", { x: left + w + 6, y: y + 15, "font-size": 13, fill: "#444" }, format(it.value)));
    })));
}

function columnsChart(points, title) {
  const W = 700, left = 10, top = 34, h0 = 120, gap = 14;
  const colW = Math.min(64, (W - left) / Math.max(points.length, 1) - gap);
  const max = Math.max(...points.map((p) => p.value), 1);
  return h("div", { class: "chart" }, svgEl("svg", { viewBox: `0 0 ${W} ${top + h0 + 28}`, role: "img", "aria-label": title },
    svgEl("text", { x: 0, y: 16, "font-size": 15, "font-weight": 600, fill: "#1f1f1f" }, title),
    points.map((p, i) => {
      const x = left + i * (colW + gap), bh = (p.value / max) * h0, y = top + h0 - bh;
      return svgEl("g", {},
        svgEl("rect", { x, y, width: colW, height: Math.max(bh, 1), rx: 3, fill: "#9f1c33" }, svgEl("title", {}, `${p.label}: ${p.value} papers`)),
        svgEl("text", { x: x + colW / 2, y: y - 5, "font-size": 13, "text-anchor": "middle", fill: "#444" }, p.value),
        svgEl("text", { x: x + colW / 2, y: top + h0 + 18, "font-size": 13, "text-anchor": "middle", fill: "#666" }, p.label));
    })));
}

async function loadTrends() {
  setContent("#trends-result", loading("Loading..."));
  try {
    const res = await api("/trends");
    const s = res.summary;
    const perYear = {};
    Object.values(state.papers).forEach((p) => { const y = fieldsOf(p).year; if (y) perYear[y] = (perYear[y] || 0) + 1; });
    const years = Object.keys(perYear).sort();
    const up = (s.emerging || []).slice(0, 8).map((e) => ({ label: e.method, value: e.share_change, note: e }));
    const down = (s.declining || []).slice(0, 8).map((e) => ({ label: e.method, value: e.share_change }));
    const fmt = (v) => `${v > 0 ? "+" : ""}${(v * 100).toFixed(0)} pts`;
    setContent("#trends-result",
      columnsChart(years.map((y) => ({ label: y, value: perYear[y] })), "Papers per year"),
      h("div", { class: "two-col" },
        up.length ? barChart(up, { title: "Rising methods", format: fmt }) : h("div", { class: "empty" }, "Not enough years to compare."),
        down.length ? barChart(down, { title: "Falling methods", color: "#888", format: fmt }) : h("div", {})),
      null);
  } catch (err) { showError("#trends-result", err); }
}

function initTrends() {
  $("#trends-btn").addEventListener("click", loadTrends);
  tabLoaders.trends = loadTrends;
  $("#topics-btn").addEventListener("click", async () => {
    const btn = $("#topics-btn");
    btn.disabled = true;
    setContent("#topics-result", loading("Running BERTopic..."));
    try {
      const res = await api("/trends?topics=true");
      const t = res.topics;
      if (!t || !t.available) { setContent("#topics-result", h("div", { class: "empty" }, (t && t.reason) || "Topic analysis is not available.")); return; }
      const years = t.years.map(String);
      setContent("#topics-result",
        h("p", { class: "muted" }, `${t.topics.length} topics · ${t.papers} papers · stability ${t.stability && t.stability.length ? t.stability[0].adjusted_rand_index : "–"}`),
        h("div", { class: "table-wrap" }, h("table", {},
          h("thead", {}, h("tr", {}, h("th", {}, "Topic (top words)"), h("th", {}, "Papers"), years.map((y) => h("th", { class: "num" }, y)), h("th", { class: "num" }, "Change"))),
          h("tbody", {}, t.topics.map((tp) => h("tr", {},
            h("td", {}, h("b", {}, tp.words.slice(0, 5).join(", "))),
            h("td", { class: "num" }, tp.papers),
            years.map((y) => {
              const v = tp.share_by_year[y] || 0;
              return h("td", { class: "num", style: `background: rgba(159,28,51,${Math.min(0.85, v * 1.6).toFixed(2)}); color:${v > 0.3 ? "#fff" : "#333"}` }, v ? pct(v) : "");
            }),
            h("td", { class: "num" }, `${tp.share_change > 0 ? "+" : ""}${(tp.share_change * 100).toFixed(0)} pts`)))))),
        null);
    } catch (err) { showError("#topics-result", err); }
    finally { btn.disabled = false; }
  });
}

// ---------------------------------------------------------------- activity

async function loadActivity() {
  setContent("#activity-result", loading("Loading..."));
  try {
    const res = await api("/auth/activity?limit=50");
    if (!res.events.length) { setContent("#activity-result", h("div", { class: "empty" }, "No activity yet.")); return; }
    setContent("#activity-result", h("div", { class: "table-wrap" }, h("table", {},
      h("thead", {}, h("tr", {}, ["Time", "Action", "Status", "Details"].map((c) => h("th", {}, c)))),
      h("tbody", {}, res.events.map((ev) => {
        const { ts, time, action, status, user_id, ...rest } = ev;
        const when = ts || time;
        return h("tr", {},
          h("td", {}, when ? new Date(when).toLocaleString() : "–"),
          h("td", {}, h("b", {}, action)),
          h("td", {}, status || "ok"),
          h("td", { class: "muted" }, Object.entries(rest).filter(([, v]) => v !== null && v !== undefined).map(([k, v]) => `${k}: ${v}`).join(" · ")));
      })))));
  } catch (err) { showError("#activity-result", err); }
}

// ---------------------------------------------------------------- start

document.addEventListener("DOMContentLoaded", async () => {
  initLogin(); initPapers(); initAsk(); initCompare(); initGaps(); initTrends();
  $("#activity-btn").addEventListener("click", loadActivity);
  tabLoaders.activity = loadActivity;
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
  state.token = store.get("rl_token");
  if (state.token) {
    try { await enterApp(); return; } catch { /* expired: fall through to login */ }
  }
  logout("");
});
