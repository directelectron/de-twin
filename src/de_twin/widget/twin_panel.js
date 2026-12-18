// twin_panel.js: the digital twin's control panel. Change the sample, design one, load a
// dataset, drive the microscope.
//
// A plain ES module with no dependencies and no build step. It is the shared contract:
//
//   * the standalone page (`de-twin gui`, served by the control face at /ui/),
//   * Jupyter (`de_twin.widget.TwinPanel`, the anywidget `render` export below),
//   * de-shell apps (Ground Crew, Autopilot), which import `createTwinPanel` and pass
//     `rpcTransport(send)` over their own message channel,
//
// all mount this one panel. One viewer, three hosts, one place to fix it (the pattern of
// de_microscope's microscope.js).
//
// Every call goes through a *transport*: `request(method, path, body)` resolving to
// `{status, ok, data}` (JSON) or `{status, ok, data_url, headers}` (images). The routes are
// the control face's (de_twin/faces/control.py), so the panel works the same wherever the
// twin runs.
//
// The Microscope tab mounts de_microscope's own viewers (stage_viewer.js, microscope.js)
// when they are served at `vendorBase` (`/vendor/de_microscope/`), and falls back to plain
// fields when de_microscope is not installed.

// ---- transports -------------------------------------------------------------------------
/** Same-origin (or `base`) HTTP: the standalone page and anything that can reach the port. */
export function httpTransport(base = "") {
  const root = base.replace(/\/$/, "");
  return {
    kind: "http",
    async request(method, path, body) {
      const init = { method, headers: {} };
      if (body !== undefined && method !== "GET") {
        init.headers["Content-Type"] = "application/json";
        init.body = JSON.stringify(body);
      }
      const r = await fetch(root + path, init);
      const ctype = r.headers.get("Content-Type") || "";
      if (ctype.startsWith("application/json")) {
        return { status: r.status, ok: r.ok, data: await r.json() };
      }
      const blob = await r.blob();
      const headers = {};
      r.headers.forEach((v, k) => { headers[k] = v; });
      return { status: r.status, ok: r.ok, data_url: URL.createObjectURL(blob), headers };
    },
    url(path) { return root + path; },
  };
}

/**
 * A message channel: `send(msg)` posts `{id, method, path, body}` to the Python side, which
 * answers with `de_twin.faces.control.handle_message`; call the returned `receive(reply)`
 * with each reply. Jupyter and de-shell hosts use this.
 */
export function rpcTransport(send) {
  let next = 1;
  const pending = new Map();
  return {
    kind: "rpc",
    request(method, path, body) {
      const id = next++;
      return new Promise((resolve) => {
        pending.set(id, resolve);
        send({ id, method, path, body: body ?? null });
      });
    },
    receive(reply) {
      const resolve = pending.get(reply.id);
      if (resolve) { pending.delete(reply.id); resolve(reply); }
    },
    url() { return null; },
  };
}

// ---- styles --------------------------------------------------------------------------------
const THEMES = {
  dark: { bg: "#16181d", panel: "#1e2128", line: "#2e333d", text: "#e6e8ec", dim: "#9aa3b2",
          accent: "#5aa9ff", danger: "#ff6b6b", ok: "#4cc38a", field: "#11131a" },
  light: { bg: "#f6f7f9", panel: "#ffffff", line: "#dfe3ea", text: "#1d2330", dim: "#5d6676",
           accent: "#1f6feb", danger: "#c62828", ok: "#1a7f4b", field: "#ffffff" },
};

function css(t) {
  return `
  .twp{font:13px/1.4 'Segoe UI',system-ui,sans-serif;color:${t.text};background:${t.bg};
       border-radius:10px;padding:10px;display:flex;flex-direction:column;gap:8px;min-width:640px}
  .twp *{box-sizing:border-box}
  .twp h3{margin:0 0 6px;font-size:13px;font-weight:600}
  .twp .bar{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
  .twp .status{color:${t.dim};font-size:12px;flex:1;min-width:200px}
  .twp .status b{color:${t.text};font-weight:600}
  .twp .err{color:${t.danger}}
  .twp .tabs{display:flex;gap:2px;border-bottom:1px solid ${t.line}}
  .twp .tab{background:none;border:none;color:${t.dim};padding:6px 12px;cursor:pointer;
            border-bottom:2px solid transparent;font:inherit}
  .twp .tab.on{color:${t.text};border-bottom-color:${t.accent}}
  .twp .body{display:grid;grid-template-columns:minmax(260px,1fr) minmax(300px,1.2fr);gap:10px}
  .twp .card{background:${t.panel};border:1px solid ${t.line};border-radius:8px;padding:10px;min-width:0}
  .twp .list{max-height:420px;overflow:auto;display:flex;flex-direction:column;gap:2px}
  .twp .grp{color:${t.dim};font-size:11px;text-transform:uppercase;letter-spacing:.05em;margin:8px 0 2px}
  .twp .item{padding:5px 8px;border-radius:6px;cursor:pointer;display:flex;justify-content:space-between;gap:6px}
  .twp .item:hover{background:${t.line}}
  .twp .item.on{background:${t.accent};color:#fff}
  .twp .item small{color:inherit;opacity:.7}
  .twp input,.twp select,.twp textarea{background:${t.field};color:${t.text};border:1px solid ${t.line};
       border-radius:6px;padding:4px 6px;font:inherit;min-width:0}
  .twp input[type=range]{padding:0}
  .twp button.b{background:${t.accent};color:#fff;border:none;border-radius:6px;padding:5px 12px;
       cursor:pointer;font:inherit}
  .twp button.b.ghost{background:none;color:${t.text};border:1px solid ${t.line}}
  .twp button.b:disabled{opacity:.5;cursor:default}
  .twp .row{display:grid;grid-template-columns:170px 1fr 74px;gap:6px;align-items:center;margin:3px 0}
  .twp .row label{color:${t.dim};overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .twp .row.wide{grid-template-columns:110px 1fr}
  .twp .opts{max-height:360px;overflow:auto;padding-right:4px}
  .twp .hint{color:${t.dim};font-size:12px}
  .twp img.view{width:100%;image-rendering:pixelated;border-radius:6px;background:#000;display:block}
  .twp .files .item{justify-content:flex-start}
  .twp .kind{font-size:11px;color:${t.dim};margin-left:auto}
  .twp .grid2{display:grid;grid-template-columns:1fr 1fr;gap:6px}
  .twp .tag{font-size:11px;padding:1px 6px;border-radius:9px;border:1px solid ${t.line};color:${t.dim}}
  `;
}

function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "html") e.innerHTML = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    e.appendChild(typeof kid === "string" || typeof kid === "number" ? document.createTextNode(String(kid)) : kid);
  }
  return e;
}

const fmt = (v) => (typeof v === "number" ? (Math.abs(v) >= 1000 || (v !== 0 && Math.abs(v) < 0.01)
  ? v.toExponential(2) : String(Math.round(v * 1000) / 1000)) : String(v));

// ---- the panel -----------------------------------------------------------------------------
/**
 * Mount the control panel into `el`.
 * options: { transport, theme: "dark"|"light", vendorBase, tabs: ["sample","data","scope"],
 *            pollMs }
 */
export function createTwinPanel(el, options = {}) {
  const transport = options.transport || httpTransport("");
  const theme = THEMES[options.theme] || THEMES.dark;
  const vendorBase = options.vendorBase ?? "/vendor/de_microscope/";
  const pollMs = options.pollMs ?? 1000;
  const listeners = {};
  let destroyed = false;
  let catalogue = null;
  let state = null;
  let timer = null;
  let tab = (options.tabs && options.tabs[0]) || "sample";

  el.innerHTML = "";
  const style = h("style", {}, css(theme));
  const root = h("div", { class: "twp" });
  el.append(style, root);

  const statusLine = h("div", { class: "status" }, "Connecting…");
  const errLine = h("div", { class: "status err" });
  const tabsEl = h("div", { class: "tabs" });
  const body = h("div");
  root.append(h("div", { class: "bar" }, statusLine), errLine, tabsEl, body);

  const emit = (ev, data) => (listeners[ev] || []).forEach((fn) => fn(data));

  async function call(method, path, payload) {
    const r = await transport.request(method, path, payload);
    if (!r.ok) {
      const msg = (r.data && r.data.error) || `HTTP ${r.status}`;
      const e = new Error(msg); e.status = r.status; e.detail = r.data || {};
      throw e;
    }
    errLine.textContent = "";
    return r;
  }
  const get = async (p) => (await call("GET", p)).data;
  const send = async (m, p, b) => (await call(m, p, b)).data;
  const image = async (p) => {
    const direct = transport.url(p);
    if (direct) return { src: direct, headers: null };
    const r = await call("GET", p);
    return { src: r.data_url, headers: r.headers || {} };
  };
  const fail = (e) => { errLine.textContent = e.message || String(e); emit("error", e); };

  function setStatus() {
    if (!state) return;
    const src = state.source === "recording"
      ? `replaying <b>${state.recording?.name ?? "a recording"}</b>`
      : `specimen <b>${state.specimen?.name || state.specimen?.kind}</b>`;
    const st = state.stage || {};
    const pos = st.x == null ? "" : ` · stage (${fmt(st.x)}, ${fmt(st.y)}) µm` +
      (st.alpha ? ` α ${fmt(st.alpha)}°` : "");
    const col = state.column?.real ? ` · column: ${state.column.host}` : "";
    statusLine.innerHTML = `${src} · ${state.camera}${pos}${col}`;
  }

  async function refreshState() {
    try {
      state = await get("/api/state");
      setStatus();
      emit("state", state);
    } catch (e) { fail(e); }
  }

  // ---- tabs
  const TABS = [["sample", "Sample"], ["data", "Data"], ["scope", "Microscope"]]
    .filter(([k]) => !options.tabs || options.tabs.includes(k));
  const views = {};
  function showTab(k) {
    tab = k;
    for (const b of tabsEl.children) b.classList.toggle("on", b.dataset.k === k);
    body.innerHTML = "";
    if (!views[k]) views[k] = BUILD[k]();
    body.appendChild(views[k].el);
    views[k].shown && views[k].shown();
  }
  for (const [k, label] of TABS) {
    tabsEl.appendChild(h("button", { class: "tab", "data-k": k, onclick: () => showTab(k) }, label));
  }

  // ---- Sample tab --------------------------------------------------------------------------
  function buildSample() {
    const search = h("input", { placeholder: "Search specimens…", style: "width:100%" });
    const list = h("div", { class: "list" });
    const left = h("div", { class: "card" }, h("h3", {}, "Choose a specimen"), search, list);

    const holder = h("select");
    const prep = h("select");
    const film = h("select");
    const seed = h("input", { type: "number", step: "1", style: "width:100%" });
    const opts = h("div", { class: "opts" });
    const applyBtn = h("button", { class: "b" }, "Build specimen");
    const savePath = h("input", { placeholder: "C:/specimens/my_specimen.yaml", style: "flex:1" });
    const saveBtn = h("button", { class: "b ghost" }, "Save as file");
    const dl = h("a", { class: "hint", href: "#" }, "download YAML");
    const preview = h("img", { class: "view", alt: "overview" });
    const desc = h("div", { class: "hint" });
    const live = h("label", { class: "hint" }, h("input", { type: "checkbox", checked: true }), " apply option changes live");
    const right = h("div", { class: "card" },
      h("h3", {}, "Design"),
      h("div", { class: "row wide" }, h("label", {}, "Holder"), holder),
      h("div", { class: "row wide" }, h("label", {}, "Preparation"), prep),
      h("div", { class: "row wide" }, h("label", {}, "Support film"), film),
      h("div", { class: "row wide" }, h("label", {}, "Seed"), seed),
      desc, h("div", { class: "grp" }, "Options"), opts, live,
      h("div", { class: "bar", style: "margin-top:8px" }, applyBtn),
      h("div", { class: "bar", style: "margin-top:8px" }, savePath, saveBtn, dl),
      h("div", { class: "grp" }, "Overview (whole holder)"), preview);
    const view = h("div", { class: "body" }, left, right);

    let draft = null; // {holder, preparation, film, seed, options, name}
    let liveTimer = null;

    function fillSelect(sel, values, cur) {
      sel.innerHTML = "";
      for (const v of values) sel.appendChild(h("option", { value: v, selected: v === cur }, v));
    }

    function renderList() {
      if (!catalogue) return;
      const q = search.value.trim().toLowerCase();
      list.innerHTML = "";
      let group = null;
      for (const it of catalogue.specimens) {
        if (q && !(`${it.name} ${it.description || ""} ${it.group}`.toLowerCase().includes(q))) continue;
        if (it.group !== group) { group = it.group; list.appendChild(h("div", { class: "grp" }, group)); }
        const on = state && state.specimen && state.specimen.name === it.name;
        list.appendChild(h("div", {
          class: "item" + (on ? " on" : ""), title: it.use || it.description || "",
          onclick: () => choose(it.name),
        }, it.name, it.family ? h("small", {}, it.family) : null));
      }
    }

    async function choose(name) {
      try {
        statusLine.textContent = `Building ${name}…`;
        state = await send("POST", "/api/specimen", { name });
        setStatus(); loadDraft(); renderList(); refreshPreview(); emit("state", state);
      } catch (e) { fail(e); setStatus(); }
    }

    function relevant(p, ho) {
      return (catalogue.relevant_options || {})[`${p}|${ho}`] || Object.keys(catalogue.options);
    }

    function optionRow(name, spec, value) {
      const label = h("label", { title: spec.doc || name }, name);
      let input, out = h("span", { class: "hint" });
      const set = (v) => {
        draft.options[name] = v;
        out.textContent = typeof v === "number" ? fmt(v) : "";
        scheduleLive(name, v);
      };
      if (spec.choices) {
        input = h("select");
        fillSelect(input, spec.choices, String(value));
        input.onchange = () => set(input.value);
      } else if (typeof spec.default === "boolean" || spec.default === null) {
        input = h("input", { type: "checkbox", checked: !!value });
        input.onchange = () => set(input.checked);
      } else if (typeof spec.default === "number" && spec.lo != null && spec.hi != null) {
        const log = spec.lo > 0 && spec.hi / spec.lo > 1000;
        const toS = (v) => log ? Math.log10(v) : v;
        const fromS = (s) => log ? 10 ** s : s;
        const step = Number.isInteger(spec.default) && !log ? 1 : (toS(spec.hi) - toS(spec.lo)) / 400;
        input = h("input", { type: "range", min: toS(spec.lo), max: toS(spec.hi), step, value: toS(value) });
        out = h("input", { type: "number", value, style: "width:74px" });
        input.oninput = () => {
          let v = fromS(parseFloat(input.value));
          if (Number.isInteger(spec.default)) v = Math.round(v);
          else v = parseFloat(v.toPrecision(4));
          out.value = v; draft.options[name] = v;
        };
        input.onchange = () => scheduleLive(name, draft.options[name]);
        out.onchange = () => { const v = parseFloat(out.value); input.value = toS(v); set(v); };
        return h("div", { class: "row", title: spec.doc || "" }, label, input, out);
      } else {
        input = h("input", { value: value ?? "" });
        if (name.endsWith("_path")) {
          const pick = h("button", { class: "b ghost", onclick: () => pickFile((p) => { input.value = p; set(p); }) }, "…");
          input.onchange = () => set(input.value);
          return h("div", { class: "row", title: spec.doc || "" }, label, input, pick);
        }
        input.onchange = () => set(typeof spec.default === "number" ? parseFloat(input.value) : input.value);
      }
      return h("div", { class: "row", title: spec.doc || "" }, label, input, out);
    }

    function renderOptions() {
      opts.innerHTML = "";
      const names = relevant(draft.preparation, draft.holder);
      for (const n of names) {
        const spec = catalogue.options[n];
        if (!spec) continue;
        const v = n in draft.options ? draft.options[n] : spec.default;
        opts.appendChild(optionRow(n, spec, v));
      }
      const p = catalogue.preparations[draft.preparation];
      desc.textContent = p ? p.doc : "";
    }

    function loadDraft() {
      const cfg = state?.specimen?.config;
      draft = cfg ? JSON.parse(JSON.stringify(cfg))
        : { holder: "mesh_grid", preparation: "nanoparticles", film: "auto", seed: 42, options: {}, name: "" };
      fillSelect(holder, catalogue.holders, draft.holder);
      fillSelect(prep, Object.keys(catalogue.preparations), draft.preparation);
      fillSelect(film, catalogue.films, draft.film);
      seed.value = draft.seed;
      renderOptions();
    }

    function structural() {
      const cfg = state?.specimen?.config;
      return !cfg || cfg.holder !== draft.holder || cfg.preparation !== draft.preparation ||
        cfg.film !== draft.film || Number(cfg.seed) !== Number(draft.seed);
    }

    function scheduleLive(name, value) {
      if (!live.querySelector("input").checked || structural()) return;
      clearTimeout(liveTimer);
      liveTimer = setTimeout(async () => {
        try {
          state = await send("PATCH", "/api/specimen", { options: { [name]: value } });
          setStatus(); refreshPreview();
        } catch (e) { fail(e); }
      }, 300);
    }

    holder.onchange = () => { draft.holder = holder.value; renderOptions(); };
    prep.onchange = () => { draft.preparation = prep.value; draft.options = {}; renderOptions(); };
    film.onchange = () => { draft.film = film.value; };
    seed.onchange = () => { draft.seed = parseInt(seed.value || "0", 10); };
    search.oninput = renderList;

    applyBtn.onclick = async () => {
      applyBtn.disabled = true;
      try {
        state = await send("POST", "/api/specimen", {
          config: { ...draft, name: draft.name || "Custom specimen", seed: Number(draft.seed) },
        });
        setStatus(); renderList(); refreshPreview(); emit("state", state);
      } catch (e) { fail(e); } finally { applyBtn.disabled = false; }
    };
    saveBtn.onclick = async () => {
      try {
        const r = await send("POST", "/api/specimen/save", { path: savePath.value });
        statusLine.textContent = `Saved ${r.path}`;
        setTimeout(setStatus, 2500);
      } catch (e) { fail(e); }
    };
    dl.onclick = async (ev) => {
      ev.preventDefault();
      try {
        const r = await call("GET", "/api/specimen.yaml");
        const href = r.data_url || transport.url("/api/specimen.yaml");
        const a = h("a", { href, download: "specimen.yaml" }); a.click();
      } catch (e) { fail(e); }
    };

    async function refreshPreview() {
      try {
        const { src } = await image(`/api/overview.png?size=384&t=${Date.now()}`);
        preview.src = src;
      } catch (e) { preview.removeAttribute("src"); }
    }

    return {
      el: view,
      shown() {
        if (catalogue) { renderList(); if (!draft) loadDraft(); refreshPreview(); }
      },
    };
  }

  // ---- file picker (server-side folders: the browser cannot hand over paths) ----------------
  let lastDir = null;
  function pickFile(onPick, { folders = false } = {}) {
    const dlg = h("div", { class: "card files", style:
      "position:fixed;inset:10% 20%;z-index:1000;display:flex;flex-direction:column;gap:6px;box-shadow:0 10px 40px #0008" });
    const where = h("input", { style: "width:100%" });
    const list = h("div", { class: "list", style: "flex:1;max-height:none" });
    const close = () => dlg.remove();
    const useFolder = h("button", { class: "b ghost", onclick: () => { onPick(where.value); close(); } }, "Use this folder");
    dlg.append(h("div", { class: "bar" }, h("h3", { style: "flex:1;margin:0" }, "Choose a file"),
      folders ? useFolder : null, h("button", { class: "b ghost", onclick: close }, "Cancel")), where, list);
    async function open(dir) {
      try {
        const r = await get("/api/files" + (dir ? `?dir=${encodeURIComponent(dir)}` : ""));
        lastDir = r.dir; where.value = r.dir; list.innerHTML = "";
        if (r.parent) list.appendChild(h("div", { class: "item", onclick: () => open(r.parent) }, "⬆  .."));
        for (const e of r.entries) {
          const isFolder = e.kind === "folder";
          list.appendChild(h("div", {
            class: "item",
            ondblclick: () => isFolder && open(e.path),
            onclick: () => {
              if (isFolder && !(folders && e.run_folder)) open(e.path);
              else { onPick(e.path); close(); }
            },
          }, (isFolder ? "📁  " : "📄  ") + e.name, h("span", { class: "kind" }, e.run_folder ? "run folder" : e.kind)));
        }
      } catch (e) { fail(e); }
    }
    where.onchange = () => open(where.value);
    document.body.appendChild(dlg);
    open(lastDir);
  }

  // ---- Data tab ----------------------------------------------------------------------------
  function buildData() {
    const path = h("input", { placeholder: "an Autopilot run folder, a DE-Server .mrc movie, or .up1/.up2", style: "flex:1" });
    const side = h("input", { type: "number", placeholder: "scan side", style: "width:100px" });
    const loadBtn = h("button", { class: "b" }, "Replay");
    const unloadBtn = h("button", { class: "b ghost" }, "Back to the specimen");
    const info = h("div", { class: "hint" });
    const sideHint = h("div", { class: "hint err" });
    const left = h("div", { class: "card" },
      h("h3", {}, "Load a dataset"),
      h("div", { class: "hint" }, "The recording becomes the camera: DE-Server/DE-MC, deapi and the shared-memory feed all serve its frames, the point under the beam for each scan position."),
      h("div", { class: "bar", style: "margin-top:8px" }, path,
        h("button", { class: "b ghost", onclick: () => pickFile((p) => { path.value = p; }) }, "File…"),
        h("button", { class: "b ghost", onclick: () => pickFile((p) => { path.value = p; }, { folders: true }) }, "Folder…")),
      h("div", { class: "bar", style: "margin-top:6px" }, side, loadBtn, unloadBtn), sideHint, info);
    const snapImg = h("img", { class: "view" });
    const right = h("div", { class: "card" }, h("h3", {}, "What the camera sees"), snapImg,
      h("div", { class: "bar", style: "margin-top:6px" },
        h("button", { class: "b ghost", onclick: () => snap() }, "Snap")));
    const view = h("div", { class: "body" }, left, right);

    function show() {
      const rec = state?.recording;
      info.innerHTML = rec
        ? `<b>${rec.name}</b> · ${rec.kind} · ${rec.field?.join("×")} points · ${rec.scans} scans · frames ${rec.frame_shape?.join("×")} ${rec.dtype}`
        : "Rendering the virtual specimen.";
      unloadBtn.disabled = !rec;
    }
    async function snap() {
      try { snapImg.src = (await image(`/api/snap.png?exposure=0.05&size=384&t=${Date.now()}`)).src; }
      catch (e) { fail(e); }
    }
    loadBtn.onclick = async () => {
      sideHint.textContent = "";
      loadBtn.disabled = true;
      try {
        const b = { path: path.value };
        if (side.value) b.side = parseInt(side.value, 10);
        state = await send("POST", "/api/recording", b);
        setStatus(); show(); emit("state", state);
      } catch (e) {
        if (e.detail && e.detail.side_needed) { sideHint.textContent = e.message + " Enter the scan side and Replay again."; side.focus(); }
        else fail(e);
      } finally { loadBtn.disabled = false; }
    };
    unloadBtn.onclick = async () => {
      try { state = await send("DELETE", "/api/recording"); setStatus(); show(); } catch (e) { fail(e); }
    };
    return { el: view, shown: show };
  }

  // ---- Microscope tab -----------------------------------------------------------------------
  function buildScope() {
    const left = h("div", { class: "card" }, h("h3", {}, "Stage"));
    const right = h("div", { class: "card" }, h("h3", {}, "Column"));
    const view = h("div", { class: "body" }, left, right);
    const stageHost = h("div");
    const scopeHost = h("div");
    const fallback = h("div");
    left.append(stageHost);
    right.append(scopeHost, fallback);
    let stage = null, scope = null, mounted = false, mapExtent = null;

    async function mount() {
      if (mounted) return;
      mounted = true;
      let vendor = null;
      if (vendorBase) {
        try {
          const base = transport.url(vendorBase) ?? vendorBase;
          vendor = {
            stage: await import(/* @vite-ignore */ base + "stage_viewer.js"),
            scope: await import(/* @vite-ignore */ base + "microscope.js"),
          };
        } catch (_) { vendor = null; }
      }
      if (vendor) {
        stage = vendor.stage.createStageViewer(stageHost, { theme: options.theme || "dark" });
        stage.on("goto", (p) => moveTo(p.x, p.y));
        scope = vendor.scope.createMicroscope(scopeHost, { theme: options.theme || "dark", showPanel: true });
        scope.on("control", async (msg) => {
          try { const r = await send("POST", "/api/column", msg); scope.setValues(r.values); } catch (e) { fail(e); }
        });
      } else {
        stageHost.append(h("div", { class: "hint" },
          "Install de_microscope next to de-twin for the stage map and the clickable column."));
      }
      fallback.append(plainControls());
      await refreshMap();
    }

    function plainControls() {
      const fields = [["StageX", "Stage X (µm)"], ["StageY", "Stage Y (µm)"], ["StageA", "Tilt α (°)"],
                      ["Magnification", "Magnification"], ["Defocus", "Defocus"], ["SpotSize", "Spot size"]];
      const inputs = {};
      const box = h("div", { class: "grid2", style: "margin-top:8px" });
      for (const [p, label] of fields) {
        inputs[p] = h("input", { type: "number", step: "any" });
        inputs[p].onchange = async () => {
          try {
            const v = parseFloat(inputs[p].value);
            const r = p === "StageX" || p === "StageY"
              ? await send("POST", "/api/stage", { [p === "StageX" ? "x" : "y"]: v })
              : await send("POST", "/api/column", { prop: p, value: v });
            update(r.values);
          } catch (e) { fail(e); }
        };
        box.append(h("label", { class: "hint" }, label), inputs[p]);
      }
      const feats = h("select", { style: "width:100%" });
      const goBtn = h("button", { class: "b ghost" }, "Go to feature");
      goBtn.onclick = () => { const o = feats.selectedOptions[0]; if (o) moveTo(+o.dataset.x, +o.dataset.y); };
      plainControls.update = update;
      plainControls.feats = feats;
      function update(values) {
        for (const [p] of fields) {
          if (document.activeElement !== inputs[p] && values[p] != null) inputs[p].value = fmt(Number(values[p]));
        }
      }
      return h("div", {}, h("div", { class: "grp" }, "Values"), box,
        h("div", { class: "grp" }, "Features on the specimen"), h("div", { class: "bar" }, feats, goBtn));
    }

    async function moveTo(x, y) {
      try { const r = await send("POST", "/api/stage", { x, y }); pushValues(r.values); } catch (e) { fail(e); }
    }

    async function refreshMap() {
      try {
        const ov = await image(`/api/overview.png?size=768&t=${Date.now()}`);
        if (ov.headers && ov.headers["x-stage-extent"]) mapExtent = JSON.parse(ov.headers["x-stage-extent"]);
        else if (ov.headers && ov.headers["X-Stage-Extent"]) mapExtent = JSON.parse(ov.headers["X-Stage-Extent"]);
        else mapExtent = (await get("/api/overview?size=768")).extent;
        const feats = (await get("/api/features")).features;
        if (stage) {
          stage.setMap({ src: ov.src, extent: mapExtent });
          stage.setTravel(Math.max(...mapExtent.map(Math.abs)));
          stage.setPoints(feats.slice(0, 50).map((f) => ({ name: f.name, x: f.x, y: f.y })));
          stage.fit();
        }
        const sel = plainControls.feats;
        if (sel) {
          sel.innerHTML = "";
          feats.forEach((f) => sel.appendChild(h("option", { "data-x": f.x, "data-y": f.y },
            `${f.name} (${fmt(f.x)}, ${fmt(f.y)})`)));
        }
      } catch (e) { fail(e); }
    }

    function pushValues(values) {
      if (scope) scope.setValues(values);
      if (stage && values.StageX != null) stage.setPosition(Number(values.StageX), Number(values.StageY));
      plainControls.update && plainControls.update(values);
    }

    async function poll() {
      if (destroyed || tab !== "scope") return;
      try { pushValues((await get("/api/column")).values); } catch (e) { /* keep polling */ }
    }

    on("state", () => { if (mounted) refreshMap(); });
    return { el: view, shown: async () => { await mount(); poll(); }, poll };
  }

  const BUILD = { sample: buildSample, data: buildData, scope: buildScope };

  function on(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); }

  async function start() {
    try {
      [catalogue, state] = await Promise.all([get("/api/catalogue"), get("/api/state")]);
      setStatus();
      showTab(tab);
    } catch (e) { fail(e); statusLine.textContent = "Not connected to a twin."; }
    timer = setInterval(async () => {
      if (destroyed) return;
      if (tab === "scope" && views.scope) views.scope.poll();
      else await refreshState();
    }, pollMs);
  }
  start();

  return {
    on(ev, fn) { on(ev, fn); return this; },
    showTab(k) { showTab(k); return this; },
    refresh: refreshState,
    get state() { return state; },
    destroy() { destroyed = true; clearInterval(timer); el.innerHTML = ""; },
  };
}

// ---- anywidget (Jupyter) -------------------------------------------------------------------
// The Python side (de_twin.widget.TwinPanel) answers {"twin_rpc": msg} with {"twin_reply": reply}.
function render({ model, el }) {
  const t = rpcTransport((msg) => model.send({ twin_rpc: msg }));
  model.on("msg:custom", (m) => { if (m && m.twin_reply) t.receive(m.twin_reply); });
  const panel = createTwinPanel(el, {
    transport: t,
    theme: model.get("theme") || "light",
    vendorBase: model.get("vendor_base") || null,
  });
  return () => panel.destroy();
}

export default { render };
