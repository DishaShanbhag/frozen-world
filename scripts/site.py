"""Build the evaluation site (GitHub Pages serves docs/ on main).

    python scripts/replay.py --runs runs --data data --seed 2 --out docs/assets --theme dark --scale 4
    python scripts/site.py --runs runs --out docs

Reads every run's results.json under --runs and the replays (GIFs, stills and
replays_s{seed}.json) under --out/assets, and writes --out/index.html plus an empty
--out/.nojekyll. All links are relative, so the folder works on any static host.

Seed status comes from the files, never from hand-written text:
    available       results.json with the current scoring version
    being rescored  results.json files exist, but all use an older scoring version
    pending         no runs for that seed yet
With two or more seeds available, the page shows their mean and the spread over seeds.
The summary sentences and each replay's "What to look for" are
written from the numbers and outcomes, so they stay true when new seeds arrive.
"""

import argparse
import hashlib
import html
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frozen_world import evaluate as E, replay as RP   # noqa: E402

BASE_URL = "https://dishashanbhag.github.io/frozen-world"
REPO_URL = "https://github.com/DishaShanbhag/frozen-world"          # the header icon opens it in a new tab
SEEDS = (0, 1, 2)                                      # one per teammate
STEMS = dict(RP.FIXES + RP.MEMORY[:1])                 # label -> run name without the seed
MEMORY_NOTE = {"Memory off": "return data, no memory"}
OUT_RGB = {"correct": "#2e7d32", "frozen": "#1565c0", "missing": "#9e9e9e", "wrong": "#c62828", "not scored": "#bdbdbd"}
WHO = {"Baseline": "the baseline", "Return data": "the return-data model", "Tracking loss": "the tracking-loss model",
       "Data + loss": "the data + loss model", "Memory off": "the model with memory off",
       "Memory on": "the model with memory on", "Teacher forced": "the teacher-forced run",
       "Free-running": "the free-running run"}
DREW = {"correct": "the right {o}", "frozen": "the old {o}", "missing": "nothing", "wrong": "something wrong",
        "not scored": "an unscored frame"}
e = html.escape


# ----------------------------------------------------------------------------
# Numbers
# ----------------------------------------------------------------------------

def collect(runs, seeds=SEEDS):
    """Per seed: its status and, when available, each model's numbers from results.json."""
    found = {s: {} for s in seeds}
    for f in sorted(Path(runs).glob("*/results.json")):
        r = json.loads(f.read_text())
        s = r["run"]["seed"]
        if s in found:
            found[s][r["name"].rsplit("_s", 1)[0]] = r
    out = {}
    for s, by_stem in found.items():
        current = {k: r for k, r in by_stem.items() if r.get("scoring_version") == E.SCORING_VERSION}
        status = "available" if current else ("rescoring" if by_stem else "pending")
        models = {}
        for label, stem in STEMS.items():
            if stem in current:
                sc = current[stem]["scores"]
                models[label] = {"candle": sc["lookaway/rollout"]["candle"], "ball": sc["test/rollout"]["ball"]}
        out[s] = {"status": status, "models": models}
    return out


def mean_view(seeds):
    """Mean (and spread) over the available seeds, per model and number."""
    out = {}
    for label in STEMS:
        have = [s["models"][label] for s in seeds if label in s["models"]]
        if not have:
            continue
        out[label] = {obj: {k: float(np.mean([h[obj][k] for h in have])) for k in have[0][obj] if k != "by_gap"}
                      for obj in ("candle", "ball")}
        out[label]["sd"] = {obj: {k: float(np.std([h[obj][k] for h in have], ddof=1)) if len(have) > 1 else 0.0
                                  for k in have[0][obj] if k != "by_gap"} for obj in ("candle", "ball")}
    return out


def pct(x):
    return "0%" if x == 0 else f"{100 * x:.1f}%"


def big(x):
    """Stat-tile figure: whole percent from 10% up, one decimal below."""
    return "0%" if x == 0 else (f"{100 * x:.0f}%" if x >= 0.1 else f"{100 * x:.1f}%")


# ----------------------------------------------------------------------------
# HTML pieces
# ----------------------------------------------------------------------------

def tag(o):
    return (f'<span class="tag" style="background:{OUT_RGB[o]};color:{"#191919" if o == "not scored" else "#fff"}">'
            f'{e(o)}</span>')


def bars(title, better, explain, rows, cols, n):
    """Ranked bar list: one series, one colour, value at the bar end, and a table twin."""
    rows = sorted(rows, key=lambda r: -r[2])
    top = max(r[2] for r in rows) or 1
    items = "".join(
        f'<div class="bar-row" tabindex="0" title="{e(lab)} ({e(sub)}): {pct(v)}">'
        f'<div class="bar-label">{e(lab)}<span>{e(sub)}</span></div>'
        f'<div class="bar-track"><div class="bar" style="width:{v / top * 100 if v else 0:.1f}%"></div></div>'
        f'<div class="bar-value">{pct(v)}</div></div>' for lab, sub, v, _ in rows)
    cell = (lambda v, sd: f"{pct(v)} ± {100 * sd:.1f}") if n > 1 else (lambda v, sd: pct(v))
    table = "".join(f"<tr><td>{e(lab)}</td><td>{e(sub)}</td>" + "".join(f"<td>{cell(v, sd)}</td>" for v, sd in extra)
                    + "</tr>" for lab, sub, _, extra in rows)
    head = "".join(f"<th>{e(c)}</th>" for c in cols)
    note = f" Mean ± spread over {n} seeds." if n > 1 else ""
    return (f'<div class="card"><div class="card-head"><h3>{e(title)}</h3><span class="better">{e(better)}</span></div>'
            f'<p class="explain">{explain}</p>{items}<details><summary>Show as a table</summary>'
            f'<table class="t"><tr><th>Model</th><th></th>{head}</tr>{table}</table><p class="tnote">{note}</p></details></div>')


def results_view(models, name, n):
    """Stat tiles, summary and the two charts for one view (a seed, or the mean of several)."""
    def sd(label, obj, k):
        return models[label].get("sd", {}).get(obj, {}).get(k, 0.0)
    cand = {l: m["candle"]["correct"] for l, m in models.items()}
    best = max(cand, key=cand.get)
    loss = max((cand[l] for l in ("Tracking loss", "Data + loss") if l in cand), default=None)
    ball = max((models[l]["ball"]["correct"] for l, _ in RP.FIXES if l in models), default=None)
    off = cand.get("Memory off")
    scope = f"Mean of {n} seeds. " if n > 1 else ""
    tiles = [("Best model", big(cand[best]), f"of candle returns drawn correctly: {WHO[best]}. {scope}".strip())]
    if off is not None:
        tiles.append(("Without memory", big(off), "Same training data as the return-data model, but it only sees the last 4 frames."))
    if loss is not None:
        tiles.append(("With the tracking loss", big(loss), "Best of tracking loss alone and data + loss."))
    if ball is not None:
        tiles.append(("The moving ball", big(ball), "of ball returns drawn correctly, best of the models with memory."))
    tiles_html = "".join(f'<div class="kpi"><div class="kpi-label">{e(a)}</div><div class="kpi-value">{b}</div>'
                         f'<div class="kpi-sub">{e(c)}</div></div>' for a, b, c in tiles)

    most = lambda x: ("" if x == 0 else "at most ") + big(x)
    said = [f"{big(cand[best])} with {WHO[best]}"]
    if off is not None and best != "Memory off":
        said.append(f"{big(off)} with memory off")
    if loss is not None and best not in ("Tracking loss", "Data + loss"):
        said.append(f"{most(loss)} with the tracking loss")
    said = "Candle returns drawn correctly: " + ", ".join(said) + "."
    if ball is not None:
        said += f" Ball returns: {most(ball)}."

    events = next(iter(models.values()))["candle"]["events"]
    per = " per seed" if n > 1 else " per model"
    chart1 = bars("Candle returns drawn correctly", "Higher is better",
                  f"Out of <b>{events:,.0f} returns</b>{per} in the look-away clips.",
                  [(l, MEMORY_NOTE.get(l, "memory on"), m["candle"]["correct"],
                    [(m["candle"][k], sd(l, "candle", k)) for k in ("correct", "frozen", "missing", "wrong")])
                   for l, m in models.items()], ["Correct", "Frozen", "Missing", "Wrong"], n)
    chart2 = bars("Ghost balls: drawn while off screen", "Lower is better",
                  "How often a ball is drawn in test-clip frames where it is <b>off screen</b>.",
                  [(l, MEMORY_NOTE.get(l, "memory on"), m["ball"]["false_alarm"],
                    [(m["ball"][k], sd(l, "ball", k)) for k in ("false_alarm", "correct")])
                   for l, m in models.items()], ["Ghost balls", "Ball returns correct"], n)
    return (f'<div class="takeaway"><b>In short · {e(name)}</b>{e(said)}</div>'
            f'<div class="kpis">{tiles_html}</div><div class="grid2">{chart1}{chart2}</div>')


def look_for(rep):
    """What each model drew at each shown return, in words."""
    o, cols, rows = rep["object"], rep["columns"], rep["rows"]
    where = lambda r: f"after {r['away']} frames away" if r["away"] else f"in test clip {r['clip']:,}"
    words = lambda j: ", ".join(f"{DREW[r['outcomes'][j]].format(o=o)} {where(r)} ({r['outcomes'][j]})" for r in rows)
    who = lambda j: WHO.get(cols[j]["label"], cols[j]["label"].lower())
    drew = [j for j in range(len(cols)) if any(r["outcomes"][j] not in ("missing", "not scored") for r in rows)]
    lead = "" if any("correct" in r["outcomes"] for r in rows) else f"No model gets the {o} right here. "
    if len(cols) == 1:
        return f"{who(0)[0].upper()}{who(0)[1:]}: {words(0)}."
    if not drew:
        return f"No model draws anything when the {o} comes back in these clips."
    if len(drew) == 1:
        rest = len(cols) - 1
        tail = "The other model draws nothing." if rest == 1 else f"The other {rest} draw nothing every time."
        return f"{lead}Only {who(drew[0])} draws anything when the {o} comes back: {words(drew[0])}. {tail}"
    text = " ".join(f"{who(j)[0].upper()}{who(j)[1:]}: {words(j)}." for j in drew)
    return lead + text + (" The others draw nothing." if len(drew) < len(cols) else "")


def clip_name(row):
    return f"{row['away']} frames away" if row["away"] else f"Test clip {row['clip']:,}"


def listing(xs):
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def replay_tabs(index):
    """Tab buttons and panels, one per replay in replays_s{seed}.json."""
    seed = index["seed"]
    meta = {
        "fixes": ("Training", "Which training brings the candle back?",
                  lambda r: f"The four models with memory, on look-away clips where the camera turns away for "
                            f"{listing(x['away'] for x in r['rows'])} frames."),
        "memory": ("Memory", "Does it need memory?",
                   lambda r: "Two models trained the same way, on return data. The only difference is memory."),
        "lengths": ("Look-away length", "Does it remember after longer look-aways?",
                    lambda r: f"The best model ({r['columns'][0]['label'].lower()}) with the camera away for "
                              f"{listing(x['away'] for x in r['rows'])} frames."),
        "modes": ("Real vs own frames", "Shown the real game, or running on its own?",
                  lambda r: "The same model run two ways. Teacher forced: it sees the real game before every frame it "
                            "draws. Free-running: it sees the real game only for the first 16 frames, then carries on "
                            "from its own drawings."),
        "ball": ("Ball", "The ball: the harder test",
                 lambda r: "Unlike the candle, the ball keeps moving while it's hidden, so the model has to work out "
                           "where it went. Test clips, models with memory."),
    }
    extra = {"lengths": lambda r: f" Over all look-away returns: {r['columns'][0]['note']}.",
             "modes": lambda r: f" Over all test returns: {r['columns'][0]['note']} teacher forced against "
                                f"{r['columns'][1]['note']} free-running (not measured on exactly the same moments)."}
    tabs, panels = "", ""
    for i, r in enumerate(index["replays"]):
        k = r["key"]
        tab, q, what = meta.get(k, (k, r["title"], lambda r: ""))
        tabs += (f'<button role="tab" id="t-{k}" aria-controls="p-{k}" aria-selected="{str(i == 0).lower()}" '
                 f'data-tab="{k}">{e(tab)}</button>')
        heads = "".join(f'<th>{e(clip_name(x))}<span class="sub">back at frame {x["t"]}</span></th>' for x in r["rows"])
        body = "".join(f'<tr><td><b>{e(c["label"])}</b><span class="sub">{e(c["note"])}</span></td>'
                       + "".join(f"<td>{tag(x['outcomes'][j])}</td>" for x in r["rows"]) + "</tr>"
                       for j, c in enumerate(r["columns"]))
        panels += (f'<section role="tabpanel" id="p-{k}" aria-labelledby="t-{k}" {"" if i == 0 else "hidden"}>'
                   f'<div class="panel-top"><div><h3>{e(q)}</h3><p>{e(what(r))}</p><div class="look"><b>What to look for'
                   f'</b><p>{e(look_for(r) + extra.get(k, lambda r: "")(r))}</p></div></div>'
                   f'<div><div class="mini">What each model drew at the moment the object came back</div>'
                   f'<table class="m"><tr><th>{e(r["object"].capitalize())} when it came back</th>{heads}</tr>{body}'
                   f'</table></div></div><div class="stage"><div class="stage-label">Replay · seed {seed} · loops, and '
                   f'pauses 1.5 s at each return</div><div class="gif"><img src="assets/{e(r["gif"])}" '
                   f'alt="{e(q)}: replay" loading="{"eager" if i == 0 else "lazy"}"></div></div></section>')
    return tabs, panels


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------

CSS = """
.viz-root{color-scheme:light;--quote:#1a7f37;--page:#f6f7f9;--surface:#ffffff;--ink:#191919;--ink2:#5f6368;--ink3:#8a8f98;--hair:#e7e7e7;--base:#c2c2c2;
 --ring:#e5e5e5;--series:#257de0;--hover:#f3f6fa;--look:#f5f5f5;--chip:#f5f5f5;--chip-edge:#e5e5e5;
 --seg-hover:rgba(0,0,0,.05);--bar-bg:rgba(255,255,255,.66);--bar-edge:rgba(0,0,0,.08);
 --bar-shine:rgba(255,255,255,.9);--bar-gloss:linear-gradient(180deg,rgba(255,255,255,.55),rgba(255,255,255,0) 70%)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--quote:#3fb950;--page:#0a0a0a;--surface:#171717;
 --ink:#ededed;--ink2:#a3a3a3;--ink3:#737373;--hair:#262626;--base:#404040;--ring:#262626;--series:#338ced;--hover:#1f1f1f;--look:#1f1f1f;
 --chip:#262626;--chip-edge:#404040;
 --seg-hover:rgba(255,255,255,.06);
 --bar-bg:rgba(23,23,23,.55);--bar-edge:rgba(255,255,255,.08);--bar-shine:rgba(255,255,255,.07);
 --bar-gloss:linear-gradient(180deg,rgba(255,255,255,.06),rgba(255,255,255,0) 70%)}}
*{box-sizing:border-box} body{margin:0}
.viz-root{background:var(--page);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;min-height:100vh}
a{color:inherit}
.topbar{position:sticky;top:0;z-index:5;background:transparent;border-bottom:1px solid var(--hair);
 transition:background-color .25s ease,border-color .25s ease,box-shadow .25s ease}
.topbar.scrolled{background:var(--bar-gloss),var(--bar-bg);border-bottom-color:var(--bar-edge);-webkit-backdrop-filter:saturate(180%) blur(16px);
 backdrop-filter:saturate(180%) blur(16px);box-shadow:inset 0 1px 0 var(--bar-shine),0 6px 20px rgba(0,0,0,.12)}
.topbar .in{max-width:1200px;margin:0 auto;padding:10px 24px;display:flex;justify-content:space-between;align-items:center;gap:16px}
.brand{font-weight:650;letter-spacing:.01em} .brand span{color:var(--ink3);font-weight:400;margin:0 8px}
.brand small{color:var(--ink2);font-weight:500;font-size:14px}
.brand{min-width:0} .gh{flex:none;display:inline-flex;align-items:center;justify-content:center;width:36px;height:36px;border-radius:999px;color:var(--ink2);
 transition:background-color .15s ease,color .15s ease} .gh:hover{color:var(--ink);background:var(--seg-hover)}
.gh svg{width:22px;height:22px;fill:currentColor}
[role=tab]:focus-visible,.gh:focus-visible{outline:2px solid var(--series);outline-offset:2px}
.wrap{max-width:1200px;margin:0 auto;padding:28px 24px 48px}
h1{font-size:34px;line-height:1.15;margin:6px 0 8px;font-weight:700;letter-spacing:-.015em}
.lede{font-size:16.5px;color:var(--ink2);margin:0}
section.block{margin-top:36px}
.section-head{display:flex;align-items:baseline;gap:12px;margin-bottom:6px}
.section-head .n{font-size:13px;color:var(--ink3);font-variant-numeric:tabular-nums}
h2{font-size:20px;margin:0;font-weight:650} h3{font-size:16px;margin:0;font-weight:650} h4{font-size:15px;margin:0 0 2px;font-weight:650}
.intro{color:var(--ink2);margin:4px 0 16px}
.card,.kpi{background:var(--surface);border:1px solid var(--ring);border-radius:16px;padding:18px 20px}
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:14px}
.step{display:flex;gap:14px;background:var(--surface);border:1px solid var(--ring);border-radius:16px;padding:16px 18px}
.step .num{flex:none;width:28px;height:28px;border-radius:50%;border:1px solid var(--base);display:flex;align-items:center;
 justify-content:center;font-weight:600;font-size:14px;color:var(--ink2)}
.step p{margin:0;color:var(--ink2);font-size:14px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px} .grid2>*,.kpis>*{min-width:0}
table.key{border-collapse:collapse;font-size:14px;width:100%;margin-top:8px}
table.key td{padding:7px 8px;border-bottom:1px solid var(--hair);vertical-align:top}
table.key tr:last-child td{border-bottom:0} table.key td:first-child{white-space:nowrap;font-weight:600;width:1%}
.tag{display:inline-block;font-weight:600;font-size:12.5px;padding:1px 8px;border-radius:4px;line-height:1.5}
.takeaway{border-left:3px solid var(--quote);padding:2px 0 2px 16px;margin:4px 0 18px}
.takeaway b{display:block;font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--ink2);margin-bottom:2px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:14px}
.kpi-label{font-size:13.5px;color:var(--ink2);font-weight:600} .kpi-value{font-size:36px;font-weight:600;margin:2px 0;letter-spacing:-.01em}
.kpi-sub{font-size:13px;color:var(--ink2)}
.card-head{display:flex;justify-content:space-between;align-items:baseline;gap:12px}
.better{font-size:12px;color:var(--ink2);background:var(--chip);border:1px solid var(--chip-edge);border-radius:999px;padding:2px 10px;white-space:nowrap}
.explain{color:var(--ink2);font-size:14px;margin:6px 0 12px}
.bar-row{display:grid;grid-template-columns:150px 1fr 58px;align-items:center;gap:12px;padding:6px 4px;border-radius:6px}
.bar-row:hover,.bar-row:focus{background:var(--hover);outline:none}
.bar-label{font-size:14px;font-weight:600;line-height:1.2} .bar-label span{display:block;font-weight:400;font-size:12px;color:var(--ink2)}
.bar-track{height:12px;border-left:1px solid var(--base)} .bar{height:12px;background:var(--series);border-radius:0 4px 4px 0}
.bar-value{text-align:right;font-size:14px;font-variant-numeric:tabular-nums}
details{margin-top:10px;overflow-x:auto} summary{cursor:pointer;color:var(--ink2);font-size:13.5px}
table.t{border-collapse:collapse;margin-top:8px;font-size:13px;font-variant-numeric:tabular-nums}
table.t td,table.t th{padding:4px 10px;border-bottom:1px solid var(--hair);text-align:left;white-space:nowrap}
.tnote{color:var(--ink3);font-size:12px;margin:6px 0 0}
.viewer{background:var(--surface);border:1px solid var(--ring);border-radius:16px;overflow:hidden}
[role=tablist]{display:flex;gap:6px;border-bottom:1px solid var(--hair);padding:12px 14px;overflow-x:auto}
[role=tab]{font:inherit;font-size:14px;background:none;border:1px solid transparent;border-radius:999px;padding:6px 14px;color:var(--ink2);
 cursor:pointer;white-space:nowrap}
[role=tab]:hover{color:var(--ink)} [role=tab][aria-selected=true]{color:var(--ink);background:var(--chip);border-color:var(--chip-edge);font-weight:600}
[role=tabpanel]{padding:20px}
.panel-top{display:grid;grid-template-columns:1fr 1.15fr;gap:24px;margin-bottom:18px} .panel-top>div{min-width:0;overflow-x:auto}
.panel-top p{margin:6px 0 12px;color:var(--ink2)}
.look{background:var(--look);border:1px solid var(--ring);border-radius:12px;padding:12px 14px}
.look b{font-size:12px;letter-spacing:.06em;text-transform:uppercase} .look p{margin:4px 0 0;color:var(--ink)}
.mini{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--ink2);font-weight:600;margin-bottom:6px}
table.m{border-collapse:collapse;font-size:13.5px;width:100%}
table.m th,table.m td{padding:7px 8px;border-bottom:1px solid var(--hair);text-align:left;vertical-align:top}
table.m th{font-weight:600;font-size:12.5px;color:var(--ink2)} table.m .sub{display:block;font-weight:400;font-size:12px;color:var(--ink3)}
.stage{background:#181818;border:1px solid #262626;border-radius:16px;padding:16px;color:#ededed}
.stage-label{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:#a3a3a3;font-weight:600;margin-bottom:10px}
.gif{text-align:center} .gif img{max-width:100%;height:auto;border-radius:6px}
code{font-size:12px}
@media (max-width:960px){.kpis{grid-template-columns:1fr 1fr} .grid2,.panel-top,.steps{grid-template-columns:1fr}}
"""

JS = """
const bar = document.querySelector('.topbar');            // plain at the top, glossy once the page scrolls
const onScroll = () => bar.classList.toggle('scrolled', window.scrollY > 4);
addEventListener('scroll', onScroll, {passive: true}); onScroll();
const tabs = [...document.querySelectorAll('[role=tab]')];             // replay tabs
function show(t) {
  tabs.forEach(x => x.setAttribute('aria-selected', x === t));
  document.querySelectorAll('[role=tabpanel]').forEach(p => p.hidden = p.id !== 'p-' + t.dataset.tab);
}
tabs.forEach((t, i) => {
  t.addEventListener('click', () => show(t));
  t.addEventListener('keydown', ev => {
    const k = {ArrowRight: 1, ArrowLeft: -1}[ev.key];
    if (k) { const n = tabs[(i + k + tabs.length) % tabs.length]; n.focus(); show(n); }
  });
});
"""

GITHUB = ('<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0c4.42 0 8 3.58 8 8a8.013 8.013 0 0 1-5.45 7.59c-.4.08-.55-.17-.55-.38 '
          '0-.27.01-1.13.01-2.2 0-.75-.25-1.23-.54-1.48 1.78-.2 3.65-.88 3.65-3.95 0-.88-.31-1.59-.82-2.15.08-.2.36-1.02-.08-2.12 0 0-.67-.22-2.2.82'
          '-.64-.18-1.32-.27-2-.27-.68 0-1.36.09-2 .27-1.53-1.03-2.2-.82-2.2-.82-.44 1.1-.16 1.92-.08 2.12-.51.56-.82 1.28-.82 2.15 0 3.06 1.86 3.75 '
          '3.64 3.95-.23.2-.44.55-.51 1.07-.46.21-1.61.55-2.33-.66-.15-.24-.6-.83-1.23-.82-.67.01-.27.38.01.53.34.19.73.9.82 1.13.16.45.68 1.31 '
          '2.69.94 0 .67.01 1.3.01 1.49 0 .21-.15.45-.55.38A7.995 7.995 0 0 1 0 8c0-4.42 3.58-8 8-8Z"/></svg>')

ICON = ("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'>"      # a ball and a candle
        "<rect width='32' height='32' rx='7' fill='%23171717'/><circle cx='11' cy='12' r='4.5' fill='%23ff3b30'/>"
        "<rect x='19' y='11' width='5' height='15' rx='1' fill='%2330d158'/></svg>")

STEPS = [("1", "The camera watches", "A red ball bounces and a green candle burns down. The model draws each next frame."),
         ("2", "It looks away", "The ball or candle leaves the view, so the model has to remember it."),
         ("3", "It looks back", "The moment it is back on screen is a <b>return</b>. We check what the model drew.")]


def play_version(out):
    """A short hash of the game's files, put on their links so a browser never mixes a cached script with new files."""
    d = Path(out) / "play"
    return hashlib.sha256(b"".join((d / n).read_bytes() for n in ("play.js", "play.css", "engine.js", "world.json"))).hexdigest()[:10]


def play_section(out):
    """The Play section, when the demo is exported into out/play (scripts/export_demo.py); "" otherwise."""
    f = Path(out) / "play" / "world.json"
    if not f.exists():
        return ""
    spec = json.loads(f.read_text())
    if spec["scoring"]["version"] != E.SCORING_VERSION:
        raise SystemExit(f"{f} was exported with scoring version {spec['scoring']['version']}, the code has "
                         f"{E.SCORING_VERSION}: run scripts/export_demo.py again")
    for name in ("engine.js", "play.js", "play.css", *(m["file"] for m in spec["models"])):
        if not (f.parent / name).exists():
            raise SystemExit(f"missing demo file {f.parent / name}")
    return """
<section class="block" id="play-it"><div class="section-head"><span class="n">02</span><h2>Live game</h2></div>
<p class="intro">Move the camera yourself. Next to the real game, two of the trained models run in your browser.
They see the real game for the first 16 frames, then draw every frame on their own. Look away from the candle, look back,
and see which model still knows where it is and how far it has burned down. Each return is scored as in the results below.
It opens with the original memory next to the <b>map memory</b>, which keeps a map of the whole world, so what leaves
the view keeps its place.</p>
<div id="play" class="pl" data-world="play/world.json"></div>
</section>
"""


def build(runs, out="docs", seeds=SEEDS, replay_seed=None, base_url=BASE_URL):
    """Write out/index.html and out/.nojekyll; returns the page path."""
    out = Path(out)
    assets = out / "assets"
    seed_info = collect(runs, seeds)
    avail = [s for s, i in seed_info.items() if i["status"] == "available"]
    if not avail:
        raise SystemExit(f"no run under {runs} has scoring version {E.SCORING_VERSION}")
    if len(avail) > 1:
        scope, models = f"mean of seeds {listing(avail)}", mean_view([seed_info[s] for s in avail])
    else:
        scope, models = f"seed {avail[0]}", seed_info[avail[0]]["models"]

    indexes = sorted(assets.glob("replays_s*.json"))
    if replay_seed is not None:
        indexes = [assets / f"replays_s{replay_seed}.json"]
    if not indexes or not indexes[-1].exists():
        raise SystemExit(f"no replays_s*.json in {assets}: run scripts/replay.py --out {assets} first")
    index = json.loads(indexes[-1].read_text())
    for r in index["replays"]:
        for f in [r["gif"], *r["stills"]]:
            if not (assets / f).exists():
                raise SystemExit(f"missing replay file {assets / f}")
    tabs, panels = replay_tabs(index)

    results = results_view(models, scope, len(avail))
    steps = "".join(f'<div class="step"><div class="num">{n}</div><div><h4>{e(t)}</h4><p>{d}</p></div></div>'
                    for n, t, d in STEPS)
    lede = ("When the camera looks away from an object and then back, does the world model redraw it where it really is "
            "now, freeze it where it was, or lose it?")
    first_still = next((p for r in index["replays"] for p in r["stills"]), index["replays"][0]["gif"])
    play = play_section(out)                                     # comes before the results when the demo is exported
    results_n, replays_n = ("03", "04") if play else ("02", "03")
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Frozen World</title>
<meta name="description" content="{e(lede)}">
<meta property="og:title" content="Frozen World"><meta property="og:description" content="{e(lede)}">
<meta property="og:type" content="website"><meta property="og:url" content="{e(base_url)}/">
<meta property="og:image" content="{e(base_url)}/assets/{e(first_still)}"><meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="{ICON}">{f'<link rel="stylesheet" href="play/play.css?v={play_version(out)}">' if play else ""}
<style>{CSS}</style></head><body><div class="viz-root">
<div class="topbar"><div class="in"><div class="brand">Frozen World<span>·</span><small>Deep Learning, Fall 2026 · Project 3</small></div>
<a class="gh" href="{REPO_URL}" target="_blank" rel="noopener" aria-label="Code on GitHub (opens in a new tab)" title="Code on GitHub">{GITHUB}</a></div></div>
<main class="wrap">
<header><h1>Frozen World</h1><p class="lede">{e(lede)}</p></header>

<section class="block"><div class="section-head"><span class="n">01</span><h2>What's being measured</h2></div>
<p class="intro">Each model is a small neural network that has learned to play a 2D game: given the last frames and the camera's
move, it draws the next frame. Every model here draws on its own after the first 16 frames, the way it would run as a game, so it
has to remember anything the camera can't see.</p>
<div class="steps">{steps}</div>
<div class="grid2">
<div class="card"><h3>The five models</h3><table class="key">
<tr><td>Baseline</td><td>Never sees a hidden object come back in training.</td></tr>
<tr><td>Return data</td><td>Half its clips show a hidden object come back.</td></tr>
<tr><td>Tracking loss</td><td>Also trained to say where hidden objects are.</td></tr>
<tr><td>Data + loss</td><td>Return data and the tracking loss together.</td></tr>
<tr><td>Memory off</td><td>Return data, but it sees only the last 4 frames.</td></tr>
</table></div>
<div class="card"><h3>What we check at each return</h3><table class="key">
<tr><td>{tag("correct")}</td><td>Drawn as it really is now.</td></tr>
<tr><td>{tag("frozen")}</td><td>Drawn as it was last seen.</td></tr>
<tr><td>{tag("missing")}</td><td>Nothing drawn there.</td></tr>
<tr><td>{tag("wrong")}</td><td>Something else: a smear, or both versions.</td></tr></table></div></div></section>
{play}
<section class="block"><div class="section-head"><span class="n">{results_n}</span><h2>Results overview</h2></div>
<p class="intro">Every number counts <b>returns</b>. Look-away clips turn the camera from the candle for 4 to 24 frames;
test clips move it at random.</p>
{results}</section>

<section class="block"><div class="section-head"><span class="n">{replays_n}</span><h2>Replays</h2></div>
<p class="intro">Each replay plays a few clips frame by frame: the real game next to what each model draws at the same moment.
Replays are from seed {index["seed"]}. Pick a question below.</p>
<div class="viewer"><div role="tablist" aria-label="Replays">{tabs}</div>{panels}</div></section>

</main></div>
<script>{JS}</script>{f'<script type="module" src="play/play.js?v={play_version(out)}"></script>' if play else ""}</body></html>"""
    out.mkdir(parents=True, exist_ok=True)
    (out / ".nojekyll").write_text("")
    (out / "index.html").write_text(page)
    return out / "index.html"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="folder with every seed's runs (each holding results.json)")
    ap.add_argument("--out", default="docs", help="site folder; replays are read from <out>/assets")
    ap.add_argument("--replay-seed", type=int, default=None, help="which replays_s{seed}.json to show (default: the only/last one)")
    ap.add_argument("--base-url", default=BASE_URL, help="public address, for link previews")
    a = ap.parse_args()
    page = build(a.runs, a.out, replay_seed=a.replay_seed, base_url=a.base_url)
    info = collect(a.runs)
    print(f"wrote {page} ({page.stat().st_size / 1e3:.0f} KB); "
          + ", ".join(f"seed {s}: {i['status']}" for s, i in info.items()))


if __name__ == "__main__":
    main()
