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
With two or more seeds available, the page opens on their mean and each seed can be
picked in the header. The summary sentences and each replay's "What to look for" are
written from the numbers and outcomes, so they stay true when new seeds arrive.
"""

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frozen_world import evaluate as E, replay as RP   # noqa: E402

REPO = "https://github.com/DishaShanbhag/frozen-world"
BASE_URL = "https://dishashanbhag.github.io/frozen-world"
SEEDS = (0, 1, 2)                                      # one per teammate
STEMS = dict(RP.FIXES + RP.MEMORY[:1])                 # label -> run name without the seed
MEMORY_NOTE = {"Memory off": "data fix, no memory"}
OUT_RGB = {"correct": "#2e7d32", "frozen": "#1565c0", "missing": "#9e9e9e", "wrong": "#c62828", "not scored": "#bdbdbd"}
WHO = {"No fix": "the model with no fix", "Data fix": "the data fix", "Loss fix": "the loss fix",
       "Both fixes": "the model with both fixes", "Memory off": "the model with memory off",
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
    loss = max((cand[l] for l in ("Loss fix", "Both fixes") if l in cand), default=None)
    ball = max((models[l]["ball"]["correct"] for l, _ in RP.FIXES if l in models), default=None)
    off = cand.get("Memory off")
    scope = f"Mean of {n} seeds. " if n > 1 else ""
    tiles = [("Best model", big(cand[best]), f"of candle returns drawn correctly: {WHO[best]}. {scope}".strip())]
    if off is not None:
        tiles.append(("Without memory", big(off), "Same training data as the data fix, but the model only sees the last 4 frames."))
    if loss is not None:
        tiles.append(("With the loss fix", big(loss), "Best of the loss fix alone and together with the data fix."))
    if ball is not None:
        tiles.append(("The moving ball", big(ball), "of ball returns drawn correctly, best of the models with memory."))
    tiles_html = "".join(f'<div class="kpi"><div class="kpi-label">{e(a)}</div><div class="kpi-value">{b}</div>'
                         f'<div class="kpi-sub">{e(c)}</div></div>' for a, b, c in tiles)

    said = [f"The candle comes back best with {WHO[best]}: {big(cand[best])} of its returns are drawn correctly."]
    rate = lambda x: ("never right (0%)" if x == 0 else f"almost never right ({big(x)})" if x < 0.05
                      else f"right {big(x)} of the time")
    if off is not None:
        said.append(f"With memory off it is {rate(off)}.")
    if loss is not None:
        said.append("With the loss fix, alone or with the data fix, it is " +
                    ("never right (0%)." if loss == 0 else f"right at most {big(loss)} of the time."))
    if ball is not None:
        said.append(f"The ball, which keeps moving while hidden, is drawn correctly at most {big(ball)} of the time.")

    events = next(iter(models.values()))["candle"]["events"]
    per = " per seed" if n > 1 else " per model"
    chart1 = bars("Candle drawn correctly when it comes back", "Higher is better",
                  f"Out of <b>{events:,.0f} moments</b>{per} when the candle comes back into view in the look-away clips, how "
                  "often the model drew it in the right place <i>and</i> at the right height (it burns down while out of view).",
                  [(l, MEMORY_NOTE.get(l, "memory on"), m["candle"]["correct"],
                    [(m["candle"][k], sd(l, "candle", k)) for k in ("correct", "frozen", "missing", "wrong")])
                   for l, m in models.items()], ["Correct", "Frozen", "Missing", "Wrong"], n)
    chart2 = bars("Ghost balls: drawn when it isn't on screen", "Lower is better",
                  "In the test clips, the share of frames where the ball is really <b>off screen</b> but the model still draws "
                  "one. A model that remembers where the ball went should not invent one.",
                  [(l, MEMORY_NOTE.get(l, "memory on"), m["ball"]["false_alarm"],
                    [(m["ball"][k], sd(l, "ball", k)) for k in ("false_alarm", "correct")])
                   for l, m in models.items()], ["Ghost balls", "Ball returns correct"], n)
    return (f'<div class="takeaway"><b>In short · {e(name)}</b>{" ".join(e(x) for x in said)}</div>'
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
        "fixes": ("Each fix", "Does each fix help?",
                  lambda r: f"The four models with memory, on look-away clips where the camera turns away for "
                            f"{listing(x['away'] for x in r['rows'])} frames."),
        "memory": ("Memory", "Does it need memory?",
                   lambda r: "Two models trained the same way, with the data fix. The only difference is memory."),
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
        stills = "".join(f'<a href="assets/{e(p)}" target="_blank" rel="noopener"><img src="assets/{e(p)}" '
                         f'alt="Key frames of one clip" loading="lazy"></a>' for p in r["stills"])
        stills_html = (f'<div class="stills"><div class="stage-label">Still pictures for the written report</div>'
                       f'<p>A PDF can\'t play a GIF, so each still shows six moments from one clip: last seen, out of '
                       f'view, just before, back in view, 4 frames later. Click one to open it full size.</p>{stills}</div>'
                       if stills else "")
        panels += (f'<section role="tabpanel" id="p-{k}" aria-labelledby="t-{k}" {"" if i == 0 else "hidden"}>'
                   f'<div class="panel-top"><div><h3>{e(q)}</h3><p>{e(what(r))}</p><div class="look"><b>What to look for'
                   f'</b><p>{e(look_for(r) + extra.get(k, lambda r: "")(r))}</p></div></div>'
                   f'<div><div class="mini">What each model drew at the moment the object came back</div>'
                   f'<table class="m"><tr><th>{e(r["object"].capitalize())} when it came back</th>{heads}</tr>{body}'
                   f'</table></div></div><div class="stage"><div class="stage-label">Replay · seed {seed} · loops, and '
                   f'pauses 1.5 s at each return</div><div class="gif"><img src="assets/{e(r["gif"])}" '
                   f'alt="{e(q)}: replay" loading="{"eager" if i == 0 else "lazy"}"></div>{stills_html}</div></section>')
    return tabs, panels


def seed_switcher(seeds, views, default):
    """Header control: the mean (with 2+ seeds), then each seed; unavailable seeds are greyed with their status."""
    items = []
    if "all" in views:
        items.append(("all", "All seeds", "Show the mean of all seeds"))
    for s, info in seeds.items():
        if info["status"] == "available":
            items.append((str(s), f"Seed {s}", f"Show seed {s}"))
        else:
            tip = "Being rescored" if info["status"] == "rescoring" else "Pending"
            items.append((None, f"Seed {s}", tip))
    out = []
    for view, label, tip in items:
        if view is None:
            out.append(f'<span class="seg-item" data-tip="{tip}" aria-label="{label}: {tip.lower()}" aria-disabled="true">'
                       f'<i class="ring"></i>{label}</span>')
        else:
            on = view == default
            out.append(f'<button type="button" class="seg-item{" active" if on else ""}" data-view="{view}" '
                       f'data-tip="{"Shown here" if on else tip}" data-off-tip="{tip}" aria-pressed="{str(on).lower()}">'
                       f'<i class="dot"></i>{label}</button>')
    return "".join(out)


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------

CSS = """
.viz-root{color-scheme:light;--page:#f6f7f9;--surface:#ffffff;--ink:#191919;--ink2:#5f6368;--ink3:#8a8f98;--hair:#e7e7e7;--base:#c2c2c2;
 --ring:#e5e5e5;--series:#257de0;--hover:#f3f6fa;--look:#f5f5f5;--chip:#f5f5f5;--chip-edge:#e5e5e5;--seg-bg:#f5f5f5;--seg-edge:#e5e5e5;
 --seg-on:#ffffff;--seg-on-edge:#e5e5e5;--live:#1a7f37;--live-halo:rgba(26,127,55,.14);--live-glow:rgba(26,127,55,.35);
 --seg-hover:rgba(0,0,0,.05);--tip-bg:#191919;--tip-ink:#ffffff;--bar-bg:rgba(255,255,255,.66);--bar-edge:rgba(0,0,0,.08);
 --bar-shine:rgba(255,255,255,.9);--bar-gloss:linear-gradient(180deg,rgba(255,255,255,.55),rgba(255,255,255,0) 70%)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--page:#0a0a0a;--surface:#171717;
 --ink:#ededed;--ink2:#a3a3a3;--ink3:#737373;--hair:#262626;--base:#404040;--ring:#262626;--series:#338ced;--hover:#1f1f1f;--look:#1f1f1f;
 --chip:#262626;--chip-edge:#404040;--seg-bg:#171717;--seg-edge:#262626;--seg-on:#262626;--seg-on-edge:#404040;--live:#3fb950;
 --live-halo:rgba(63,185,80,.18);--live-glow:rgba(63,185,80,.55);--seg-hover:rgba(255,255,255,.06);--tip-bg:#262626;--tip-ink:#ededed;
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
.seeds{display:flex;align-items:center;gap:6px;font-size:13px} .seeds .lbl{color:var(--ink2);margin-right:4px}
.seg{display:inline-flex;gap:2px;padding:3px;border-radius:999px;background:var(--seg-bg);border:1px solid var(--seg-edge)}
.seg-item{position:relative;display:inline-flex;align-items:center;gap:7px;padding:4px 12px;border-radius:999px;font:inherit;font-size:13px;
 color:var(--ink3);background:none;border:1px solid transparent;cursor:pointer;transition:background-color .15s ease,color .15s ease}
.seg-item:not(.active):hover{color:var(--ink2);background:var(--seg-hover)}
.seg-item[data-tip]:hover::after{content:attr(data-tip);position:absolute;top:calc(100% + 9px);right:0;white-space:nowrap;
 background:var(--tip-bg);color:var(--tip-ink);border:1px solid var(--seg-edge);border-radius:8px;padding:5px 10px;font-size:12px;
 font-weight:500;box-shadow:0 8px 20px rgba(0,0,0,.25);pointer-events:none;z-index:10}
.seg-item .ring{width:7px;height:7px;border-radius:50%;border:1.5px solid currentColor;opacity:.75}
.seg-item .dot{width:8px;height:8px;border-radius:50%;background:var(--ink3)}
.seg-item.active{color:var(--ink);background:var(--seg-on);border-color:var(--seg-on-edge);font-weight:600;box-shadow:0 1px 2px rgba(0,0,0,.18)}
.seg-item.active .dot{background:var(--live);box-shadow:0 0 0 3px var(--live-halo),0 0 10px var(--live-glow)}
.seg-item:focus-visible,[role=tab]:focus-visible{outline:2px solid var(--series);outline-offset:2px}
.wrap{max-width:1200px;margin:0 auto;padding:28px 24px 48px}
h1{font-size:34px;line-height:1.15;margin:6px 0 2px;font-weight:700;letter-spacing:-.015em}
.subtitle{font-size:20px;font-weight:500;color:var(--ink);margin:0 0 10px} .lede{font-size:16.5px;color:var(--ink2);margin:0}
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
.takeaway{background:var(--surface);border:1px solid var(--ring);border-radius:16px;padding:14px 18px;margin-bottom:14px}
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
.legend{display:flex;flex-wrap:wrap;gap:8px 22px;font-size:13.5px;color:var(--ink2);margin:0 0 14px}
.legend span{display:inline-flex;align-items:center;gap:8px} .sw{display:inline-block;width:14px;height:14px;border-radius:3px}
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
.stills{margin-top:20px;border-top:1px solid #262626;padding-top:16px} .stills p{color:#a3a3a3;font-size:13.5px;margin:0 0 12px}
.stills a img{width:calc(33.3% - 10px);min-width:260px;max-width:100%;border-radius:10px;margin:0 10px 10px 0;border:1px solid #262626}
footer{margin-top:28px;padding-top:16px;border-top:1px solid var(--hair);color:var(--ink2);font-size:12.5px}
code{font-size:12px}
@media (max-width:960px){.kpis{grid-template-columns:1fr 1fr} .grid2,.panel-top,.steps{grid-template-columns:1fr} .topbar .in{flex-wrap:wrap}}
"""

JS = """
const bar = document.querySelector('.topbar');            // plain at the top, glossy once the page scrolls
const onScroll = () => bar.classList.toggle('scrolled', window.scrollY > 4);
addEventListener('scroll', onScroll, {passive: true}); onScroll();
const segs = [...document.querySelectorAll('.seg-item[data-view]')];    // seed switcher
function pick(s) {
  segs.forEach(x => { const on = x === s; x.classList.toggle('active', on); x.setAttribute('aria-pressed', on);
                      x.dataset.tip = on ? 'Shown here' : x.dataset.offTip; });
  document.querySelectorAll('.view').forEach(v => v.hidden = v.dataset.view !== s.dataset.view);
}
segs.forEach(s => s.addEventListener('click', () => pick(s)));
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

ICON = ("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'>"      # a ball and a candle
        "<rect width='32' height='32' rx='7' fill='%23171717'/><circle cx='11' cy='12' r='4.5' fill='%23ff3b30'/>"
        "<rect x='19' y='11' width='5' height='15' rx='1' fill='%2330d158'/></svg>")

STEPS = [("1", "The camera watches", "Each clip is 64 frames of a small game: a red ball bouncing, a green candle burning down, "
          "and blue scenery. The model sees the frames and draws the next one."),
         ("2", "It looks away", "The camera pans so the ball or candle leaves the view. Nothing on screen shows where it is "
          "now, so the model has to remember it."),
         ("3", "It looks back", "The first frame the object is back on screen is a <b>return</b>. We check what the model "
          "drew there.")]


def build(runs, out="docs", seeds=SEEDS, replay_seed=None, base_url=BASE_URL):
    """Write out/index.html and out/.nojekyll; returns the page path."""
    out = Path(out)
    assets = out / "assets"
    seed_info = collect(runs, seeds)
    avail = [s for s, i in seed_info.items() if i["status"] == "available"]
    if not avail:
        raise SystemExit(f"no run under {runs} has scoring version {E.SCORING_VERSION}")
    views = {str(s): (f"seed {s}", seed_info[s]["models"], 1) for s in avail}
    if len(avail) > 1:
        views["all"] = (f"mean of seeds {listing(avail)}", mean_view([seed_info[s] for s in avail]), len(avail))
    default = "all" if "all" in views else str(avail[0])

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

    result_views = "".join(f'<div class="view" data-view="{k}" {"" if k == default else "hidden"}>{results_view(m, name, n)}</div>'
                           for k, (name, m, n) in views.items())
    steps = "".join(f'<div class="step"><div class="num">{n}</div><div><h4>{e(t)}</h4><p>{d}</p></div></div>'
                    for n, t, d in STEPS)
    lede = ("When the camera looks away from an object and then back, does the world model redraw it where it really is "
            "now, freeze it where it was, or lose it?")
    first_still = next((p for r in index["replays"] for p in r["stills"]), index["replays"][0]["gif"])
    built = datetime.now(timezone.utc).strftime("%d %b %Y")
    status = ", ".join(f"seed {s} {'shown' if i['status'] == 'available' else 'being rescored' if i['status'] == 'rescoring' else 'pending'}"
                       for s, i in seed_info.items())
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Frozen World · Object-return evaluation</title>
<meta name="description" content="{e(lede)}">
<meta property="og:title" content="Frozen World · Object-return evaluation"><meta property="og:description" content="{e(lede)}">
<meta property="og:type" content="website"><meta property="og:url" content="{e(base_url)}/">
<meta property="og:image" content="{e(base_url)}/assets/{e(first_still)}"><meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="{ICON}">
<style>{CSS}</style></head><body><div class="viz-root">
<div class="topbar"><div class="in"><div class="brand">Frozen World<span>·</span><small>Deep Learning, Fall 2026 · Project 3</small></div>
<div class="seeds"><span class="lbl">Training seed</span><div class="seg" role="group" aria-label="Training seed">
{seed_switcher(seed_info, views, default)}</div></div></div></div>
<main class="wrap">
<header><h1>Frozen World</h1><p class="subtitle">Object-return evaluation</p><p class="lede">{e(lede)}</p></header>

<section class="block"><div class="section-head"><span class="n">01</span><h2>What is being measured</h2></div>
<p class="intro">Each model is a small neural network that has learned to play a 2D game: given the last frames and the camera's
move, it draws the next frame. Every model here draws on its own after the first 16 frames, the way it would run as a game, so it
has to remember anything the camera can't see.</p>
<div class="steps">{steps}</div>
<div class="grid2">
<div class="card"><h3>What we check at each return</h3><table class="key">
<tr><td>{tag("correct")}</td><td>Drawn where it really is now. For the candle, also at its new, shorter height.</td></tr>
<tr><td>{tag("frozen")}</td><td>Drawn exactly as it was last seen, as if time stopped while nobody looked.</td></tr>
<tr><td>{tag("missing")}</td><td>Nothing drawn there: the model has forgotten it.</td></tr>
<tr><td>{tag("wrong")}</td><td>Something else: a smear, both versions, or paint spilling around it.</td></tr></table></div>
<div class="card"><h3>The five models</h3><table class="key">
<tr><td>No fix</td><td>Trained only on clips where nothing hidden ever comes back.</td></tr>
<tr><td>Data fix</td><td>Half of its training clips show a hidden object coming back.</td></tr>
<tr><td>Loss fix</td><td>Also trained to say where the ball and candle are, even when hidden.</td></tr>
<tr><td>Both fixes</td><td>The data fix and the loss fix together.</td></tr>
<tr><td>Memory off</td><td>Trained like the data fix, but sees only the last 4 frames. All others keep a running memory.</td></tr>
</table></div></div></section>

<section class="block"><div class="section-head"><span class="n">02</span><h2>Results at a glance</h2></div>
<p class="intro">Every number counts <b>returns</b>. The look-away clips are scripted: the camera watches the candle, turns away
for 4 to 24 frames, then turns back. The test clips move the camera at random. Pick a seed at the top right.</p>
{result_views}</section>

<section class="block"><div class="section-head"><span class="n">03</span><h2>Replays</h2></div>
<p class="intro">Each replay plays a few clips frame by frame: the real game next to what each model draws at the same moment.
Replays are from seed {index["seed"]}. Pick a question below.</p>
<div class="legend"><span><i class="sw" style="background:#000;outline:2px solid #fff;outline-offset:-5px;box-shadow:0 0 0 1px #555"></i>Top strip: the whole world; white box = camera view</span>
<span><i class="sw" style="background:#78909c"></i>Blue-grey border: model still shown the real game (first 16 frames)</span>
<span><i class="sw" style="background:#ef6c00"></i>Orange border: model running on its own</span>
<span><i class="sw" style="background:#fdd835"></i>Yellow bar: an object just came back (the replay pauses)</span></div>
<div class="viewer"><div role="tablist" aria-label="Replays">{tabs}</div>{panels}</div></section>

<footer>Numbers come from each run's <code>results.json</code> (scoring version {E.SCORING_VERSION}); {status}. The result tags
come from the same scoring, run on exactly the clips shown, and clips are picked by a fixed rule, never by how a model did.
Built {built} with <code>scripts/replay.py</code> and <code>scripts/site.py</code> ·
<a href="{REPO}">source on GitHub</a>.</footer>
</main></div>
<script>{JS}</script></body></html>"""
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
