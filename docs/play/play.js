// Frozen World, playable: the Play section of the results page. The real game runs here in JavaScript
// (engine.js) and two of the trained models run next to it in the visitor's browser (ONNX Runtime Web), one
// frame at a time, exactly as in the report: the first 16 frames are real, then each model sees only its own.
import * as G from "./engine.js";

const OUT_COLOUR = { correct: "#2e7d32", frozen: "#1565c0", missing: "#6b6b6b", wrong: "#c62828", "not scored": "#3d3d3d" };
const FPS = 6;
const SCALE = 10, WORLD_SCALE = 8, GROUND = 2;        // screen pixels per game pixel; ground strip in game pixels
const HOLD_AT_RETURN = 900;                            // ms the game holds on a frame where an object came back
const BADGE_FRAMES = 12;                               // frames a return's badge stays up
const S = {};                                          // the game's whole state
const ui = {};

const root = document.getElementById("play");
if (root) setup(root).catch(e => { console.error(e); root.append(`The game could not start: ${e.message}`); });

// ---------------------------------------------------------------------------------------------------------
// Setup and the page's controls
// ---------------------------------------------------------------------------------------------------------

async function setup(root) {
  const spec = await (await fetch(root.dataset.world, { cache: "no-cache" })).json();   // never a stale copy
  Object.assign(S, {
    spec, cfg: spec.game, sc: spec.scoring, scen: Float32Array.from(spec.scenery), k: spec.model.k,
    ctx: spec.model.context, T: spec.game.clip_len, hShape: spec.model.memory_shape,
    models: Object.fromEntries(spec.models.map(m => [m.key, m])), base: new URL(root.dataset.world, location.href),
    sessions: {}, ort: null, view: "game", tally: {},
    running: false, busy: false, loaded: false, nextAt: 0, held: 0, tap: 0, plan: [],
    panels: firstPanels(spec.models),
  });
  build(root);
  newRound(seedFromHash() ?? 7);
  draw();
  requestAnimationFrame(loop);
  if (seedFromHash() !== null) root.closest("section")?.scrollIntoView();    // a link to a world opens at the game
}

// The two models shown at first: the return-data model and the map memory (or the baseline), or else the first
// ones the world file has, so a world file with other model names still starts.
function firstPanels(models) {
  const keys = models.map(m => m.key), picked = ["return_data", "map_memory", "baseline"].filter(k => keys.includes(k)).slice(0, 2);
  for (const k of keys) if (picked.length < 2 && !picked.includes(k)) picked.push(k);
  return picked.map(key => ({ key, mode: "own" }));
}

const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) k === "class" ? e.className = v : k === "text" ? e.textContent = v : e.setAttribute(k, v);
  e.append(...kids);
  return e;
};

function seg(name, options, value, label) {
  const g = el("div", { class: "pl-seg", role: "group", "aria-label": label });
  for (const [v, text] of options) {
    const b = el("button", { type: "button", "data-set": name, "data-v": v, "aria-pressed": String(v === value), text });
    g.append(b);
  }
  return g;
}

function build(root) {
  const models = S.spec.models;
  const picker = i => {                                  // a model panel's title is the list to pick its model from
    const s = el("select", { class: "pl-name", "data-pick": String(i), "aria-label": i ? "Right model" : "Left model" });
    for (const m of models) s.append(el("option", { value: m.key, text: m.label }));
    s.value = S.panels[i].key;
    return s;
  };
  const feed = i => {                                    // beside it: what that model is given to draw from
    const g = el("div", { class: "pl-seg pl-feed", role: "group", "aria-label": `What the ${i ? "right" : "left"} model is fed` });
    for (const [v, word, tip] of [["own", "Own", "On its own frames: after the first 16 it draws from its own drawings"],
                                  ["real", "Real", "Shown the real frames: it is given the real frame at every step"]])
      g.append(el("button", { type: "button", "data-set": "mode", "data-i": String(i), "data-v": v, title: tip,
                              "aria-pressed": String(S.panels[i].mode === v) }, word, el("span", { class: "pl-wide", text: " frames" })));
    return g;
  };
  const view = (id, title) => {
    const c = el("canvas", { width: String(S.cfg.view_w * SCALE), height: String((S.cfg.height + GROUND) * SCALE) });
    const head = el("figcaption", {},
      el("div", { class: "pl-head" }, ...(title ? [el("b", { class: "pl-name", text: title })] : [picker(+id), feed(+id)])),
      el("span", { class: "pl-status" }));
    const box = el("div", { class: "pl-canvas" }, c, el("div", { class: "pl-badge", hidden: "" }),
                   ...(id === "real" ? [] : [el("div", { class: "pl-busy", hidden: "", text: "Catching up…" })]));
    const foot = el("div", { class: "pl-foot" });
    const f = el("figure", { class: "pl-view", "data-panel": id }, head, box, foot);
    return { f, c, head, box, foot, badge: box.querySelector(".pl-badge"), busy: box.querySelector(".pl-busy"),
             name: head.querySelector(".pl-name"), status: head.querySelector(".pl-status") };
  };
  ui.world = el("canvas", { width: String(S.cfg.world_w * WORLD_SCALE), height: String((S.cfg.height + GROUND) * WORLD_SCALE),
                            class: "pl-worldcanvas", role: "img", "aria-label": "The whole world, with the camera's view boxed" });
  ui.views = { real: view("real", "Real game"), 0: view("0", ""), 1: view("1", "") };
  ui.views.real.status.textContent = "what the camera really sees";
  ui.frame = el("span", { class: "pl-frame" });          // the two readouts head the buttons they belong to
  ui.seed = el("span", { class: "pl-seed" });
  const group = (label, ...kids) => el("div", { class: "pl-group" },
    typeof label === "string" ? el("div", { class: "pl-mini", text: label }) : label, el("div", { class: "pl-row" }, ...kids));
  ui.banner = el("p", { class: "pl-banner", "aria-live": "polite" });
  ui.meter = el("canvas", { width: "720", height: "170", class: "pl-meter", role: "img",
                            "aria-label": "Pixel error of each model, frame by frame" });
  ui.tally = el("div", { class: "pl-tally" });
  ui.play = el("button", { type: "button", class: "pl-primary", "data-act": "play", text: "Pause" });
  ui.error = el("p", { class: "pl-error", role: "alert", hidden: "" });
  ui.meterKey = el("div", { class: "pl-key" });
  ui.cover = el("div", { class: "pl-cover" },
    el("div", { class: "pl-cover-in" },
      el("button", { type: "button", class: "pl-start", "data-act": "start", text: "▶  Play" }),
      el("p", {}, "Move the camera with ← → .", el("br"), "Look away from the candle, look back, and see which model remembers it."),
      el("p", { class: "pl-small" })));                    // empty until Play is pressed: loading and error messages go here
  const pad = el("div", { class: "pl-pad" },
    el("button", { type: "button", "data-move": "-1", "aria-label": "Move the camera left", text: "◀" }),
    el("button", { type: "button", "data-move": "1", "aria-label": "Move the camera right", text: "▶" }));
  ui.stage = el("div", { class: "pl-stage", tabindex: "0", role: "group",
                         "aria-label": "Frozen World game. Arrow keys move the camera, space pauses." },
    el("div", { class: "pl-bar" },                         // above the game: the view and the camera, looking away, the round
      el("div", { class: "pl-cluster" },
         group("View", seg("view", [["game", "Game"], ["raw", "Raw"]], S.view, "How drawings are shown")),
         group("Camera", pad)),
      group("Look away from the candle for",
            ...[8, 16, 24].map(n => el("button", { type: "button", "data-look": String(n), text: `${n} frames` }))),
      group(el("div", { class: "pl-mini" }, ui.frame, " · ", ui.seed),
            ui.play,
            el("button", { type: "button", "data-act": "again", text: "Restart" }),
            el("button", { type: "button", "data-act": "new", text: "New world" }))),
    el("figure", { class: "pl-world" }, ui.world,
       el("figcaption", { text: "The whole world. The box is the camera: the models only ever see what is inside it." })),
    el("div", { class: "pl-views" }, ui.views.real.f, ui.views[0].f, ui.views[1].f),
    ui.banner,
    el("div", { class: "pl-bottom" },
       el("div", {}, el("div", { class: "pl-mini", text: "Pixel error, frame by frame (root mean square, % of full brightness)" }),
          ui.meterKey, ui.meter),
       el("div", {}, el("div", { class: "pl-mini", text: "Returns scored this visit" }), ui.tally)),
    ui.cover);
  ui.under = [...ui.stage.children].filter(c => c !== ui.cover);
  ui.under.forEach(c => { c.inert = true; });           // nothing behind the start card can be reached until it is gone
  root.append(ui.stage, ui.error);
  wire();
}

function wire() {
  const st = ui.stage;
  st.addEventListener("click", ev => {
    const b = ev.target.closest("button");
    if (!b) return;
    if (b.dataset.act) act(b.dataset.act);
    if (b.dataset.look) lookAway(+b.dataset.look);
    if (b.dataset.set === "mode") setMode(+b.dataset.i, b.dataset.v);
    else if (b.dataset.set) setOption(b.dataset.set, b.dataset.v);
  });
  st.addEventListener("change", ev => { if (ev.target.dataset.pick !== undefined) pick(+ev.target.dataset.pick, ev.target.value); });
  const move = d => {                                    // a press: one step now if paused, else on the next frame
    S.tap = d;
    if (S.loaded && !S.running) act("step");
  };
  for (const b of st.querySelectorAll("[data-move]")) {
    const d = +b.dataset.move;
    b.addEventListener("pointerdown", ev => {
      ev.preventDefault();
      b.setPointerCapture(ev.pointerId);               // the release reaches this button even if the page shifts under it
      S.held = d;
      move(d);
    });
    const up = () => { if (S.held === d) S.held = 0; };
    for (const e of ["pointerup", "pointercancel", "lostpointercapture"]) b.addEventListener(e, up);
    b.addEventListener("click", ev => { if (ev.detail === 0) move(d); });     // pressed with the keyboard: one step
  }
  const moveKey = ev => ({ ArrowLeft: -1, ArrowRight: 1, a: -1, d: 1, A: -1, D: 1 }[ev.key]);
  st.addEventListener("keydown", ev => {
    if (ev.target.tagName === "SELECT" || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const d = moveKey(ev);
    if (d) { ev.preventDefault(); S.held = d; if (!ev.repeat) move(d); return; }
    const k = ev.key.toLowerCase();
    if ((k === " " || k === "enter") && ev.target.closest("button")) return;   // on a button: press that button
    if (k === "enter" && !S.loaded) return void start();
    if (k === " ") { ev.preventDefault(); if (!ev.repeat) act("play"); }
    else if (ev.repeat) return;
    else if (k === ".") act("step");
    else if (k === "n") act("new");
    else if (k === "r") act("again");
    else if (k === "g") setOption("view", S.view === "game" ? "raw" : "game");
  });
  // A key released anywhere stops the camera, and so does focus leaving the game: no key can stay "held".
  addEventListener("keyup", ev => { const d = moveKey(ev); if (d && S.held === d) S.held = 0; });
  st.addEventListener("focusout", ev => { if (!st.contains(ev.relatedTarget)) S.held = 0; });
  addEventListener("blur", () => { S.held = 0; });
  document.addEventListener("visibilitychange", () => { if (document.hidden && S.running) act("play"); });
  new IntersectionObserver(es => {
    S.visible = es[es.length - 1].isIntersecting;
    if (!S.visible && S.running) act("play");
  }).observe(st);
  addEventListener("hashchange", () => {                 // a link to another world
    const seed = seedFromHash();
    if (seed !== null && seed !== S.seed && S.loaded) act("new", seed);
  });
}

async function act(what, seed) {
  if (what === "start" || !S.loaded) return what === "start" || what === "play" ? start() : undefined;
  if (what === "play") {
    if (S.t >= S.T - 1 || (!S.running && S.visible === false)) return;
    S.running = !S.running;
    S.nextAt = 0;
  } else if (what === "step") {
    S.running = false;
    await whenIdle(async () => { try { await advance(); } catch (e) { showError(e); } });
  } else if (what === "new" || what === "again") {
    await whenIdle(async () => { commitRound(); newRound(what === "new" ? seed ?? newSeed() : S.seed); });
    S.running = true;
    ui.stage.focus({ preventScroll: true });
  }
  draw();
}

async function start() {
  if (S.loaded || S.starting) return;
  S.starting = true;
  const button = ui.cover.querySelector(".pl-start"), note = ui.cover.querySelector(".pl-small");
  button.disabled = true;
  try {
    note.textContent = "Loading the model runtime…";
    S.ort ??= await import(S.spec.runtime.url + "ort.wasm.min.mjs");
    S.ort.env.wasm.wasmPaths = S.spec.runtime.url;
    S.ort.env.wasm.numThreads = 1;
    note.textContent = "Loading the models…";
    for (const p of S.panels) await session(p.key);
  } catch (e) {
    button.disabled = false;
    note.textContent = `Could not load the models (${e.message}). Check the connection and press Play again; ` +
                       "if it keeps failing, reload the page.";
    return;
  } finally { S.starting = false; }
  S.loaded = true;
  ui.cover.hidden = true;
  ui.under.forEach(c => { c.inert = false; });
  newRound(S.seed);
  S.running = true;
  ui.stage.focus({ preventScroll: true });
  draw();
}

async function session(key) {
  if (!S.sessions[key]) {
    const made = S.ort.InferenceSession.create(new URL(S.models[key].file, S.base).href,
                                               { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    S.sessions[key] = made;
    made.catch(() => { if (S.sessions[key] === made) delete S.sessions[key]; });   // a failed download can be tried again
  }
  return S.sessions[key];
}

async function whenIdle(fn) {
  while (S.busy) await new Promise(r => setTimeout(r, 15));
  S.busy = true;
  try { return await fn(); } finally { S.busy = false; }
}

const pause = () => new Promise(r => setTimeout(r));     // lets the page draw and take input

function say(text) {                                     // a note in the banner
  S.banner = { t: S.t, note: text };
  draw();
}

async function setMode(i, v) {                           // one model's feed: its own frames, or the real ones
  const p = S.panels[i];
  if (p.mode === v) return;
  p.mode = v;
  for (const b of ui.views[i].f.querySelectorAll('[data-set="mode"]')) b.setAttribute("aria-pressed", String(b.dataset.v === v));
  if (S.loaded) await recompute(p);
  draw();
}

function setOption(name, v) {
  S[name] = v;
  for (const b of ui.stage.querySelectorAll(`[data-set="${name}"]`)) b.setAttribute("aria-pressed", String(b.dataset.v === v));
  draw();
}

async function pick(i, key) {
  const p = S.panels[i], old = p.key, v = ui.views[i];
  ui.stage.focus({ preventScroll: true });               // the keys go back to the game, not to the list
  if (!S.loaded) { p.key = key; resetPanel(p); return draw(); }
  p.want = key;
  v.busy.hidden = false;
  try { await session(key); }                            // download outside the lock: the game plays on meanwhile
  catch (e) {
    if (p.want === key) {
      ui.stage.querySelector(`[data-pick="${i}"]`).value = old;
      v.busy.hidden = true;
      say(`Could not load ${S.models[key].label} (${e.message}). Still showing ${S.models[old].label}.`);
    }
    return;
  }
  if (p.want !== key) return;                            // another model was picked meanwhile
  p.key = key;
  await recompute(p);
  draw();
}

/** Run a panel's model again from frame 0 to now: after a model or mode change, as if it had played all along. */
async function recompute(p) {
  const v = ui.views[S.panels.indexOf(p)];
  v.busy.hidden = false;
  await new Promise(r => requestAnimationFrame(() => setTimeout(r)));     // "Catching up…" is on screen first
  await whenIdle(async () => {
    try {
      resetPanel(p);
      for (let t = 0; t < S.t; t++) {
        await stepPanel(p, t);
        if (t % 6 === 5) await pause();
      }
    } catch (e) { showError(e); }
    finally { v.busy.hidden = true; }
  });
}

// ---------------------------------------------------------------------------------------------------------
// The game: rounds of 64 frames, as every training clip
// ---------------------------------------------------------------------------------------------------------

function seedFromHash() {
  const m = /world=(\d+)/.exec(location.hash);
  return m ? +m[1] : null;
}
const newSeed = () => 1 + Math.floor(Math.random() * 99999);

function newRound(seed) {
  S.seed = seed;
  S.world = G.sampleWorld(S.cfg, G.rng(seed));
  const s0 = { ...G.objectsAt(S.world, 0, S.cfg), cam_x: S.world.cam0 };
  Object.assign(S, { t: 0, actions: [], plan: [], held: 0, tap: 0, banner: null, returns: {}, committed: false,
                     states: [s0], real: [G.render(s0, S.cfg, S.scen)] });
  S.panels.forEach(resetPanel);
  ui.error.hidden = true;
  if (S.loaded) history.replaceState(null, "", `#world=${seed}`);
}

// A model's memory: its own shape (a map memory is wider than the view), else the world file's.
const hShape = key => S.models[key].memory_shape ?? S.hShape;

function resetPanel(p) {
  const zeros = new Float32Array(S.real[0].length), m = S.models[p.key];
  Object.assign(p, { frames: [S.real[0]], hist: [...Array(S.k - 1).fill(zeros), S.real[0]],
                     h: new Float32Array(hShape(p.key).reduce((a, b) => a * b)), at: m.at ?? null,
                     err: [0], results: [], badge: null, ghosts: [[]] });
}

// What a panel's model is given as frame t: the real frame for the first 16 frames (or always, when fed real frames), else its own.
const feedsReal = (p, t) => p.mode === "real" || t < S.ctx;
// Whether a return at frame t counts for that feed: the report scores free-running from frame 16 on.
const counts = (p, t) => p.mode === "real" || t >= S.ctx;
const FED = { own: "own frames", real: "real frames" };

async function stepPanel(p, t) {                       // the model draws frame t + 1
  const n = S.real[0].length, win = new Float32Array(S.k * n);
  p.hist.slice(-S.k).forEach((f, i) => win.set(f, i * n));
  const a = new Float32Array(3);
  a[S.actions[t] + 1] = 1;
  const sess = await session(p.key), T = S.ort.Tensor;
  const feeds = { window: new T("float32", win, [1, S.k * 3, S.cfg.height, S.cfg.view_w]),
                  action: new T("float32", a, [1, 3]), h: new T("float32", p.h, [1, ...hShape(p.key)]) };
  if (p.at !== null) feeds.at = new T("float32", Float32Array.of(p.at), [1]);   // a map memory: where the camera is on it
  const out = await sess.run(feeds);
  const frame = Float32Array.from(out.frame.data);
  p.h = Float32Array.from(out.h_out.data);
  if (p.at !== null) p.at = out.at_out.data[0];
  p.frames.push(frame);
  p.hist.push(feedsReal(p, t + 1) ? S.real[t + 1] : frame);
  p.err.push(G.rmsError(frame, S.real[t + 1]));
  score(p, t + 1);
}

function returnsAt(t) {                                // objects that came back at frame t (the same for every model)
  if (!(t in S.returns)) {
    S.returns[t] = G.OBJECTS.map(obj => {
      const r = G.returnAt(S.states, t, obj, S.cfg, S.sc);
      return r && { ...r, info: G.informative(r, S.states[t], S.cfg, S.scen, S.sc) };
    }).filter(Boolean);
  }
  return S.returns[t];
}

function score(p, t) {
  const n = S.cfg.height * S.cfg.view_w, f = p.frames[t];
  for (const r of returnsAt(t)) {
    const ch = r.obj === "ball" ? 0 : 1, drawn = f.subarray(ch * n, (ch + 1) * n);
    const outcome = r.info.ok ? G.classify(drawn, r.info.tru, r.info.frz, S.cfg.height, S.cfg.view_w, S.sc) : "not scored";
    const result = { t, obj: r.obj, gap: r.gap, outcome, counted: r.info.ok && counts(p, t),
                     painted: outcome === "missing" && G.ghost(drawn, S.sc) };      // missing, yet something solid is drawn
    p.results.push(result);
    p.badge = { ...result, frozen: r.frozen };
  }
  const v = G.visibility(S.states[t], S.cfg);
  p.ghosts[t] = G.OBJECTS.filter((obj, ch) => v[`${obj}_hid`] && G.ghost(f.subarray(ch * n, (ch + 1) * n), S.sc));
}

async function advance() {
  if (S.t >= S.T - 1) return false;
  let a = S.plan.length ? S.plan[0] : (S.tap || S.held);
  const cam = S.states[S.t].cam_x, t1 = S.t + 1;
  a = G.legal(cam, a, S.cfg);
  const s = { ...G.objectsAt(S.world, t1, S.cfg), cam_x: cam + a * S.cfg.cam_step };
  const before = S.panels.map(p => ({ n: p.frames.length, hist: p.hist.length, results: p.results.length, h: p.h, at: p.at,
                                      badge: p.badge }));
  S.actions.push(a); S.states.push(s); S.real.push(G.render(s, S.cfg, S.scen));
  try {
    for (const p of S.panels) await stepPanel(p, S.t);
  } catch (e) {                                          // a model failed: put the frame back as it was
    S.actions.pop(); S.states.pop(); S.real.pop(); delete S.returns[t1];
    S.panels.forEach((p, i) => {
      const b = before[i];
      p.frames.length = p.err.length = p.ghosts.length = b.n;
      p.hist.length = b.hist; p.results.length = b.results; p.h = b.h; p.at = b.at; p.badge = b.badge;
    });
    throw e;
  }
  if (S.plan.length) S.plan.shift();
  S.tap = 0;
  S.t = t1;
  const back = returnsAt(t1);
  if (back.length) S.banner = { t: t1, back };
  if (S.t >= S.T - 1) S.running = false;
  return back.some(r => r.info.ok);
}

async function loop(now) {
  requestAnimationFrame(loop);
  if (!S.running || S.busy || now < S.nextAt) return;
  S.busy = true;
  try {
    const hold = await advance();
    S.nextAt = performance.now() + 1000 / FPS + (hold ? HOLD_AT_RETURN : 0);
    draw();
  } catch (e) { S.running = false; showError(e); draw(); }
  finally { S.busy = false; }
}

async function lookAway(gap) {
  if (!S.loaded) return;
  await whenIdle(async () => {
    const s = S.states[S.t];
    if (s.candle_h < 0.5) return say("The candle has burnt out. Start a new world.");
    const plan = G.lookAwayPlan(s.cam_x, s.candle_x, gap, S.cfg, Math.random() < 0.5 ? G.RIGHT : G.LEFT);
    if (plan.length > S.T - 1 - S.t)
      return say(`Not enough frames left in this round to look away for ${gap} frames. Start a new world.`);
    if (G.objectsAt(S.world, S.t + plan.length, S.cfg).candle_h < 0.5)
      return say("The candle will have burnt out before the camera is back. Try fewer frames, or a new world.");
    S.plan = plan;
    S.running = true;
    S.nextAt = 0;
  });
  ui.stage.focus({ preventScroll: true });
  draw();
}

/** This round's counted returns per model and feed on screen (the same model with the same feed on both sides counts once). */
function roundCounts() {
  const out = {};
  for (const p of S.panels) {
    const k = `${p.key}|${p.mode}`;
    if (k in out || !p.results) continue;
    const scored = p.results.filter(r => r.counted);
    if (!scored.length) continue;
    const row = out[k] = { ball: {}, candle: {} };
    for (const r of scored) row[r.obj][r.outcome] = (row[r.obj][r.outcome] ?? 0) + 1;
  }
  return out;
}

function addCounts(tally, round) {
  for (const [k, row] of Object.entries(round)) {
    const into = tally[k] ??= { ball: {}, candle: {} };
    for (const obj of G.OBJECTS) for (const [o, n] of Object.entries(row[obj])) into[obj][o] = (into[obj][o] ?? 0) + n;
  }
  return tally;
}

function commitRound() {                               // a round joins the visit's tally when it is left, once
  if (S.committed || !S.loaded) return;
  addCounts(S.tally, roundCounts());
  S.committed = true;
}

// ---------------------------------------------------------------------------------------------------------
// Drawing: the game view (Option B), or the raw pixels
// ---------------------------------------------------------------------------------------------------------

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const off = document.createElement("canvas");

function glow(ctx, x, y, r, rgb, a) {
  const g = ctx.createRadialGradient(x, y, 0, x, y, r);
  g.addColorStop(0, `rgba(${rgb},${a})`);
  g.addColorStop(1, `rgba(${rgb},0)`);
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.fillStyle = g;
  ctx.fillRect(x - r, y - r, 2 * r, 2 * r);
  ctx.restore();
}

function drawBall(ctx, x, y, r) {
  glow(ctx, x, y, 2.3 * r, "255,70,60", 0.22);
  const g = ctx.createRadialGradient(x - 0.38 * r, y - 0.42 * r, 0.08 * r, x, y, r);
  g.addColorStop(0, "#ffa194");
  g.addColorStop(0.38, "#e2342c");
  g.addColorStop(1, "#6e120d");
  ctx.fillStyle = g;
  ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill();
  ctx.fillStyle = "rgba(255,255,255,0.55)";
  ctx.beginPath(); ctx.ellipse(x - 0.38 * r, y - 0.46 * r, 0.25 * r, 0.16 * r, -0.5, 0, 2 * Math.PI); ctx.fill();
}

function drawCandle(ctx, x, top, w, bottom, s) {
  const cx = x + w / 2, r = Math.min(0.35 * s, w / 2);
  glow(ctx, cx, top, 5.5 * s, "255,120,40", 0.2);
  const g = ctx.createLinearGradient(x, 0, x + w, 0);
  g.addColorStop(0, "#f8eed2"); g.addColorStop(0.55, "#eedeb8"); g.addColorStop(1, "#b9a47c");
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.moveTo(x, bottom); ctx.lineTo(x, top + r); ctx.quadraticCurveTo(x, top, x + r, top);
  ctx.lineTo(x + w - r, top); ctx.quadraticCurveTo(x + w, top, x + w, top + r); ctx.lineTo(x + w, bottom);
  ctx.closePath(); ctx.fill();
  ctx.fillStyle = "#3b2a1a";
  ctx.fillRect(cx - 0.06 * s, top - 0.35 * s, 0.12 * s, 0.38 * s);           // the wick
  const fy = top - 1.15 * s, fh = 1.1 * s, fw = 0.5 * s;
  glow(ctx, cx, fy, 2.4 * s, "255,150,50", 0.55);
  ctx.beginPath();                                                            // a teardrop flame
  ctx.moveTo(cx, fy - fh);
  ctx.bezierCurveTo(cx + 1.2 * fw, fy - 0.2 * fh, cx + fw, fy + 0.55 * fh, cx, fy + 0.6 * fh);
  ctx.bezierCurveTo(cx - fw, fy + 0.55 * fh, cx - 1.2 * fw, fy - 0.2 * fh, cx, fy - fh);
  const f = ctx.createRadialGradient(cx, fy + 0.3 * fh, 0, cx, fy, 1.1 * fh);
  f.addColorStop(0, "#fff7dc"); f.addColorStop(0.45, "#ffd27a"); f.addColorStop(1, "rgba(255,140,40,0.85)");
  ctx.fillStyle = f;
  ctx.fill();
}

/** Paint a frame (W x H game pixels) at s screen pixels each. shapes: clean ball and candle to draw on top, with
 *  `hide(x, y)` telling which of the frame's own ball and candle pixels they replace. */
function paint(ctx, frame, W, H, s, view, shapes = {}) {
  const n = W * H, w = W * s, h = H * s, gh = GROUND * s;
  ctx.save();
  ctx.clearRect(0, 0, w, h + gh);
  if (view === "raw") {
    const img = new ImageData(W, H);
    for (let i = 0; i < n; i++) {
      img.data[4 * i] = 18 + 237 * clamp(frame[i], 0, 1);
      img.data[4 * i + 1] = 18 + 237 * clamp(frame[n + i], 0, 1);
      img.data[4 * i + 2] = 18 + 237 * clamp(frame[2 * n + i], 0, 1);
      img.data[4 * i + 3] = 255;
    }
    off.width = W; off.height = H;
    off.getContext("2d").putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, w, h);
    ctx.fillStyle = "#101010";
    ctx.fillRect(0, h, w, gh);
    ctx.restore();
    return;
  }
  let g = ctx.createLinearGradient(0, 0, 0, h);                              // dusk sky
  g.addColorStop(0, "#080a1c"); g.addColorStop(1, "#28245a");
  ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);
  g = ctx.createLinearGradient(0, 0.55 * h, 0, h);
  g.addColorStop(0, "rgba(255,140,90,0)"); g.addColorStop(1, "rgba(255,140,90,0.10)");
  ctx.fillStyle = g; ctx.fillRect(0, 0.55 * h, w, 0.45 * h);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {                  // scenery: buildings, by brightness
    const v = frame[2 * n + y * W + x];
    if (v < 0.03) continue;
    const tone = clamp((v - 0.25) / 0.6, 0, 1), band = 1 - 0.09 * (y % 2);
    ctx.fillStyle = `rgba(${(34 + 78 * tone) * band | 0},${(42 + 90 * tone) * band | 0},${(78 + 108 * tone) * band | 0},${Math.min(v / 0.28, 1)})`;
    ctx.fillRect(x * s, y * s, s, s);
    const above = y ? frame[2 * n + (y - 1) * W + x] : 0;
    if (v - above > 0.05) {
      ctx.fillStyle = `rgba(170,190,235,${0.5 * Math.min(v - above, 1)})`;
      ctx.fillRect(x * s, y * s, s, Math.max(2, 0.18 * s));
    }
  }
  const pixels = (ch, rgb, hide) => {                                         // the frame's own paint
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const v = frame[ch * n + y * W + x];
      if (v < 0.03 || (hide && hide(x, y))) continue;
      ctx.fillStyle = `rgba(${rgb},${Math.min(v, 1)})`;
      ctx.fillRect(x * s, y * s, s, s);
    }
  };
  pixels(1, "238,222,184", shapes.candle && shapes.candle.hide);
  if (view === "game" && shapes.candle && shapes.candle.h > 0.3)
    drawCandle(ctx, shapes.candle.x * s, (H - shapes.candle.h) * s, S.cfg.candle_w * s, h, s);
  pixels(0, "226,52,44", shapes.ball && shapes.ball.hide);
  if (view === "game" && shapes.ball) drawBall(ctx, shapes.ball.x * s, shapes.ball.y * s, (S.cfg.ball_r + 0.25) * s);
  g = ctx.createLinearGradient(0, h, 0, h + gh);                              // ground, with a faint reflection
  g.addColorStop(0, "#1a1a30"); g.addColorStop(1, "#0a0a16");
  ctx.fillStyle = g; ctx.fillRect(0, h, w, gh);
  ctx.save();
  ctx.globalAlpha = 0.22;
  ctx.translate(0, 2 * h); ctx.scale(1, -1);
  ctx.drawImage(ctx.canvas, 0, h - gh, w, gh, 0, h - gh, w, gh);
  ctx.restore();
  ctx.fillStyle = "rgba(255,255,255,0.08)"; ctx.fillRect(0, h, w, 1);
  g = ctx.createRadialGradient(w / 2, (h + gh) / 2, 0.35 * Math.max(w, h), w / 2, (h + gh) / 2, 0.75 * Math.max(w, h));
  g.addColorStop(0, "rgba(0,0,0,0)"); g.addColorStop(1, "rgba(0,0,0,0.35)");
  ctx.fillStyle = g; ctx.fillRect(0, 0, w, h + gh);
  ctx.restore();
}

/** Clean shapes from the true state (the real game), in coordinates relative to the left edge `cam`. */
function trueShapes(state, cam, width) {
  const bx = state.ball_x - cam, cx = state.candle_x - cam, r = S.cfg.ball_r + 0.5;
  return { ball: bx + r > 0 && bx - r < width ? { x: bx, y: state.ball_y, hide: () => true } : null,
           candle: state.candle_h > 0 && cx + S.cfg.candle_w > 0 && cx < width
             ? { x: cx, h: state.candle_h, hide: () => true } : null };
}

/** Clean shapes read out of a model's drawing, only where it paints an object solidly and in one place. */
function readShapes(frame) {
  const H = S.cfg.height, W = S.cfg.view_w, n = H * W;
  const b = G.readBall(frame.subarray(0, n), H, W, S.cfg), c = G.readCandle(frame.subarray(n, 2 * n), H, W, S.cfg);
  return { ball: b && { x: b.x, y: b.y, hide: b.inside }, candle: c && { x: c.x, h: c.h, hide: c.inside } };
}

function draw() {
  if (!S.states) return;
  const t = S.t, st = S.states[t], cfg = S.cfg, H = cfg.height;
  const wctx = ui.world.getContext("2d");                     // the whole world, with the camera's box
  paint(wctx, G.render(st, cfg, S.scen, 0, cfg.world_w), cfg.world_w, H, WORLD_SCALE, S.view === "raw" ? "raw" : "game",
        trueShapes(st, 0, cfg.world_w));
  wctx.save();
  wctx.fillStyle = "rgba(0,0,0,0.42)";
  wctx.fillRect(0, 0, st.cam_x * WORLD_SCALE, H * WORLD_SCALE);
  wctx.fillRect((st.cam_x + cfg.view_w) * WORLD_SCALE, 0, (cfg.world_w - st.cam_x - cfg.view_w) * WORLD_SCALE, H * WORLD_SCALE);
  wctx.strokeStyle = "#ffffff"; wctx.lineWidth = 3;
  wctx.strokeRect(st.cam_x * WORLD_SCALE + 1.5, 1.5, cfg.view_w * WORLD_SCALE - 3, H * WORLD_SCALE - 3);
  wctx.restore();

  const view = ui.views.real;
  paint(view.c.getContext("2d"), S.real[t], cfg.view_w, H, SCALE, S.view,
        S.view === "game" ? trueShapes(st, st.cam_x, cfg.view_w) : {});
  S.panels.forEach((p, i) => drawPanel(p, ui.views[i], t));

  const over = t >= S.T - 1;
  ui.frame.textContent = `Frame ${t} of ${S.T - 1}`;
  ui.seed.textContent = `World ${S.seed}`;
  ui.play.textContent = S.running ? "Pause" : over ? "Round over" : "Play";
  ui.play.disabled = over;
  ui.stage.querySelector('[data-act="new"]').classList.toggle("pl-primary", over);
  for (const b of ui.stage.querySelectorAll("[data-look]")) b.disabled = !S.loaded || S.plan.length > 0 || over || st.candle_h < 0.5;
  const b = S.banner && t - S.banner.t <= BADGE_FRAMES ? S.banner : null;
  const said = b && b.note ? b.note : b ? b.back.map(r => {
    const shown = S.panels.filter((p, i) => S.panels.findIndex(q => q.key === p.key && q.mode === p.mode) === i);
    const differ = new Set(shown.map(p => p.mode)).size > 1, early = shown.filter(p => !counts(p, r.t));
    const drew = shown.map(p => [p, p.results.find(x => x.t === r.t && x.obj === r.obj)])
      .filter(([, x]) => x && x.outcome !== "not scored")
      .map(([p, x]) => `${S.models[p.key].label}${differ ? ` (${FED[p.mode]})` : ""}: ${x.outcome}.`).join(" ");
    const note = !early.length ? "" : early.length === shown.length ? " Not counted: the models were still watching the real game."
      : " Not counted on own frames: that model was still watching the real game.";
    return `Frame ${r.t}: the ${r.obj} came back into view after ${r.gap - 1} frames out of sight` +
           (r.info.ok ? `. ${drew}${note}` : `, but ${r.info.why}, so this return is not scored.`);
  }).join(" ") : S.plan.length ? "Looking away from the candle…" : "";
  const text = over && !(b && b.t === t) ? `Round over: that was ${S.T} frames, the length of every clip the models were trained on. ` +
                                           "Start a new world, or play this one again." : said;
  if (ui.banner.textContent !== text) ui.banner.textContent = text;
  drawMeter();
  drawTally();
}

function drawPanel(p, v, t) {
  const m = S.models[p.key], f = p.frames[Math.min(t, p.frames.length - 1)], st = S.states[t];
  const colour = m.colour === "#666666" ? "#a3a3a3" : m.colour;
  v.f.style.setProperty("--model", colour);
  v.name.title = m.about;
  // The switch beside the list says what the model is fed; this line only counts down the frames it still watches the real game.
  v.status.textContent = p.mode === "real" || t > S.ctx ? ""
    : t === S.ctx ? "last frame drawn from real frames"                      // frame 16 is still drawn from real frames only
    : `watching the real game, ${S.ctx - t} more frame${S.ctx - t === 1 ? "" : "s"}`;
  if (!S.loaded) {                                                            // before Play: an empty sky
    const ctx = v.c.getContext("2d");
    paint(ctx, new Float32Array(S.real[0].length), S.cfg.view_w, S.cfg.height, SCALE, "game");
    v.badge.hidden = true;
    v.foot.textContent = m.about;
    return;
  }
  const ctx = v.c.getContext("2d");
  paint(ctx, f, S.cfg.view_w, S.cfg.height, SCALE, S.view, S.view === "game" ? readShapes(f) : {});
  const badge = p.badge && t - p.badge.t <= BADGE_FRAMES && p.badge.t <= t ? p.badge : null;
  v.badge.hidden = !badge;
  if (badge) {
    v.badge.textContent = `${badge.obj === "ball" ? "Ball" : "Candle"} back: ${badge.outcome}` +
      (badge.painted ? " (drawn elsewhere or too small)" : "") + (badge.outcome !== "not scored" && !badge.counted ? " · not counted" : "");
    v.badge.style.background = OUT_COLOUR[badge.outcome];
  }
  const ghosts = p.ghosts[t] ?? [];
  const round = summary(p.results);
  v.foot.replaceChildren(
    ...(ghosts.length ? [el("span", { class: "pl-ghost", text: `drawing a ${ghosts.join(" and a ")} that is off screen` })] : []),
    el("span", { text: round || "No returns counted yet this round." }));
}

function summary(results) {
  const parts = [];
  for (const obj of ["candle", "ball"]) {
    const rs = results.filter(r => r.obj === obj && r.counted);
    if (!rs.length) continue;
    const c = Object.fromEntries(G.OUTCOMES.map(o => [o, rs.filter(r => r.outcome === o).length]));
    parts.push(`${obj}: ${G.OUTCOMES.filter(o => c[o]).map(o => `${c[o]} ${o}`).join(", ")}`);
  }
  return parts.length ? `This round, ${parts.join("; ")}.` : "";
}

function drawMeter() {
  const c = ui.meter, ctx = c.getContext("2d"), W = c.width, H = c.height, L = 44, R = 12, Tp = 10, B = 26;
  ctx.clearRect(0, 0, W, H);
  if (!S.panels[0].err) return;
  ui.meterKey.replaceChildren(...S.panels.map((p, i) => el("span", {},
    el("i", { class: i ? "pl-line pl-dashed" : "pl-line", style: `color:${S.models[p.key].colour === "#666666" ? "#a3a3a3" : S.models[p.key].colour}` }),
    S.models[p.key].label + (S.panels.some(q => q.mode !== p.mode) ? ` (${FED[p.mode]})` : ""))));
  const top = Math.max(0.15, ...S.panels.flatMap(p => p.err)) * 1.1;
  const x = f => L + (W - L - R) * f / (S.T - 1), y = v => Tp + (H - Tp - B) * (1 - v / top);
  ctx.font = "12px system-ui, sans-serif"; ctx.fillStyle = "#8a8f98"; ctx.strokeStyle = "#2a2a2a"; ctx.lineWidth = 1;
  for (const v of [0, 0.05, 0.1, 0.15].filter(v => v <= top)) {
    ctx.beginPath(); ctx.moveTo(L, y(v)); ctx.lineTo(W - R, y(v)); ctx.stroke();
    ctx.fillText(`${Math.round(100 * v)}%`, 6, y(v) + 4);
  }
  for (const f of [0, 16, 32, 48, 63]) ctx.fillText(String(f), x(f) - 6, H - 8);
  if (S.panels.some(p => p.mode === "own")) {
    ctx.save(); ctx.setLineDash([2, 4]); ctx.strokeStyle = "#a3a3a3";
    ctx.beginPath(); ctx.moveTo(x(S.ctx), Tp); ctx.lineTo(x(S.ctx), H - B); ctx.stroke(); ctx.restore();
    ctx.fillText("own frames from here", x(S.ctx) + 5, Tp + 11);
  }
  S.panels.forEach((p, i) => {
    const m = S.models[p.key];
    ctx.strokeStyle = m.colour === "#666666" ? "#a3a3a3" : m.colour; ctx.lineWidth = 2.2; ctx.setLineDash(i ? [5, 3] : []);
    ctx.beginPath();
    p.err.forEach((v, f) => f === 0 ? ctx.moveTo(x(f), y(v)) : ctx.lineTo(x(f), y(v)));
    ctx.stroke();
  });
  ctx.setLineDash([]);
}

function drawTally() {
  const rows = [];
  const merged = {};
  for (const [k, v] of Object.entries(S.tally)) merged[k] = { ball: { ...v.ball }, candle: { ...v.candle } };
  if (!S.committed && S.loaded) addCounts(merged, roundCounts());              // the round being played, live
  for (const [k, v] of Object.entries(merged)) { const [key, mode] = k.split("|"); rows.push({ key, mode, ball: v.ball, candle: v.candle }); }
  if (!rows.length) { ui.tally.replaceChildren(el("p", { class: "pl-small", text: "Nothing yet: returns appear here as you play. On their own frames, a return counts from frame 16 on, as in the report." })); return; }
  const cells = counts => G.OUTCOMES.map(o => el("td", { class: "pl-n", text: String(counts[o] ?? 0) }));
  const dot = o => el("i", { class: "pl-dot", style: `background:${OUT_COLOUR[o]}` });
  const head = [el("tr", {}, el("th", {}), el("th", {}), el("th", { colspan: "4", text: "Candle returns" }),
                    el("th", { colspan: "2", text: "Ball returns" })),
                el("tr", {}, el("th", { text: "Model" }), el("th", { text: "Fed" }),
                    ...G.OUTCOMES.map(o => el("th", { class: "pl-n" }, dot(o), o)),
                    el("th", { class: "pl-n" }, dot("correct"), "correct"), el("th", { class: "pl-n", text: "other" }))];
  const body = rows.map(r => el("tr", {}, el("td", { text: S.models[r.key].label }),
    el("td", { text: FED[r.mode] }), ...cells(r.candle),
    el("td", { class: "pl-n", text: String(r.ball.correct ?? 0) }),
    el("td", { class: "pl-n", text: String(G.OUTCOMES.slice(1).reduce((a, o) => a + (r.ball[o] ?? 0), 0)) })));
  ui.tally.replaceChildren(el("table", {}, el("thead", {}, ...head), el("tbody", {}, ...body)));
}

function showError(e) {
  console.error(e);
  ui.error.textContent = `The game stopped: ${e.message}. Start a new world, or reload the page.`;
  ui.error.hidden = false;
}

// For automated checks: a model run on a given world and moves, without the page (see tests and scripts).
window.FrozenWorldPlay = {
  async rollout(key, world, actions, mode = "own") {
    if (!S.loaded) await start();
    S.running = false;
    let frames;
    await whenIdle(async () => {
      const p = { key, mode }, keep = { world: S.world, states: S.states, real: S.real, actions: S.actions, returns: S.returns };
      try {
        S.world = world; S.returns = {}; S.actions = actions;
        S.states = [{ ...G.objectsAt(world, 0, S.cfg), cam_x: world.cam0 }];
        for (let t = 0; t < actions.length; t++)
          S.states.push({ ...G.objectsAt(world, t + 1, S.cfg), cam_x: S.states[t].cam_x + actions[t] * S.cfg.cam_step });
        S.real = S.states.map(s => G.render(s, S.cfg, S.scen));
        resetPanel(p);
        for (let t = 0; t < actions.length; t++) await stepPanel(p, t);
        frames = p.frames.slice(1).map(f => Array.from(f));
      } finally { Object.assign(S, keep); }
    });
    return frames;
  },
  get state() { return { t: S.t, mode: S.panels.every(p => p.mode === S.panels[0].mode) ? S.panels[0].mode : "mixed", view: S.view, loaded: S.loaded, running: S.running, seed: S.seed,
                         cam: S.states[S.t].cam_x, actions: [...S.actions], world: S.world, states: S.states.length,
                         panels: S.panels.map(p => ({ key: p.key, mode: p.mode, frames: p.frames?.length, results: p.results })),
                         tally: addCounts(JSON.parse(JSON.stringify(S.tally)), S.committed ? {} : roundCounts()) }; },
};
