"""Build the evaluation site (GitHub Pages serves docs/ on main).

    python scripts/replay.py --runs runs --data data --seed 0 --out docs/assets --theme dark --scale 4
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
HOW = {"Baseline": "Never sees a hidden object come back in training.",       # what sets each model apart
       "Return data": "Half its training clips show a hidden object come back.",
       "Tracking loss": "Also trained to say where hidden objects are.",
       "Data + loss": "Return data and the tracking loss together.",
       "Memory off": "Return data, but it sees only the last 4 frames."}
FIXES = {"original": ("Return data", "The same model as above."),                      # setting in results/weighted_loss.json
         "weighted": ("Weighted loss", "The same model. In training, pixels that come back into view count 10 times."),
         "map": ("Map memory", "A memory that keeps a place for everything the camera can reach."),
         "map weighted": ("Map + weighted loss", "Both improvements together.")}
LONGER = {"original": "longer", "weighted": "weighted longer", "map": "map longer", "map weighted": "map weighted longer"}   # 3x the training
MEANS = {"correct": "As it really is now: shorter, because it kept burning.", "frozen": "As it was last seen, as if time had stopped.",
         "missing": "Nothing is drawn there.", "wrong": "Something else: a smear, or both versions at once."}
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
    return "0%" if x == 0 else "<0.1%" if x < 0.0005 else f"{100 * x:.1f}%"


def big(x):
    """For sentences and bar labels: whole percent from 10% up, one decimal below."""
    return f"{100 * x:.0f}%" if x >= 0.1 else pct(x).replace("<", "under ")


# ----------------------------------------------------------------------------
# HTML pieces
# ----------------------------------------------------------------------------

def mark(o):
    """An outcome's colour mark and its name, the same everywhere on the page."""
    return f'<span class="mark"><i class="o-{o.replace(" ", "-")}"></i>{e(o.capitalize())}</span>'


def say(who):
    return who[0].upper() + who[1:]


def outcome_chart(models, n, how=HOW):
    """One bar per model, split into the four outcomes of its candle returns, and a table twin."""
    rows = sorted(models.items(), key=lambda kv: -kv[1]["candle"]["correct"]) if how is HOW else list(models.items())
    spread = lambda m, k: f" ± {100 * m['sd']['candle'][k]:.1f}" if n > 1 else ""
    body = table = ""
    for label, m in rows:
        spoken = ", ".join(f"{pct(m['candle'][k])} {k}" for k in E.OUTCOMES)
        parts = "".join(f'<i class="o-{k}" style="flex-grow:{100 * m["candle"][k]:.2f}" data-tip="{e(label)}: '
                        f'{pct(m["candle"][k])}{spread(m, k)} {k}">{big(m["candle"][k]) if m["candle"][k] >= 0.08 else ""}</i>'
                        for k in E.OUTCOMES if m["candle"][k] >= 0.002)
        body += (f'<div class="row"><div class="who"><b>{e(label)}</b><span>{e(how[label])}</span></div>'
                 f'<div class="stack" role="img" aria-label="{e(label)}: {e(spoken)}">{parts}</div>'
                 f'<div class="value">{pct(m["candle"]["correct"])}</div></div>')
        table += (f"<tr><td>{e(label)}</td>" + "".join(f"<td>{pct(m['candle'][k])}{spread(m, k)}</td>" for k in E.OUTCOMES) + "</tr>")
    marks, heads = "".join(mark(k) for k in E.OUTCOMES), "".join(f"<th>{k.capitalize()}</th>" for k in E.OUTCOMES)
    return (f'<div class="key">{marks}<span class="value-head">Correct</span></div>{body}{twin(heads, table, n)}')


def twin(heads, table, n):
    """The same numbers as a table, folded away under a chart."""
    note = f'<p class="note">Mean ± spread over {n} seeds.</p>' if n > 1 else ""
    return (f'<details><summary>Show as a table</summary><div class="scroll"><table class="t"><tr><th>Model</th>{heads}</tr>'
            f'{table}</table></div>{note}</details>')


def ghost_chart(models, n):
    """How often each model draws a ball that is off screen: one bar per model on a 0 to 100% scale, and a table twin."""
    rows = sorted(models.items(), key=lambda kv: kv[1]["ball"]["false_alarm"])
    spread = lambda m, k: f" ± {100 * m['sd']['ball'][k]:.1f}" if n > 1 else ""
    body = "".join(f'<div class="row slim"><div class="who"><b>{e(label)}</b></div><div class="track"><i style="width:'
                   f'{100 * m["ball"]["false_alarm"]:.1f}%" data-tip="{e(label)}: a ball drawn in {pct(m["ball"]["false_alarm"])}'
                   f'{spread(m, "false_alarm")} of these frames"></i></div><div class="value">{pct(m["ball"]["false_alarm"])}</div></div>'
                   for label, m in rows)
    table = "".join(f"<tr><td>{e(label)}</td><td>{pct(m['ball']['false_alarm'])}{spread(m, 'false_alarm')}</td>"
                    f"<td>{pct(m['ball']['correct'])}{spread(m, 'correct')}</td></tr>" for label, m in rows)
    return body + twin("<th>Ghost balls</th><th>Ball returns correct</th>", table, n)


def results_view(models, name, n, improved=""):
    """The candle and ball sections. Headings and sentences follow from the numbers."""
    cand = {l: m["candle"]["correct"] for l, m in models.items()}
    ranked = sorted(cand, key=cand.get, reverse=True)
    best, second = ranked[0], (ranked[1] if len(ranked) > 1 else None)
    most = lambda x: ("" if x == 0 else "at most ") + big(x)
    lead = f"{say(WHO[best])} draws {big(cand[best])} of candle returns correctly."
    if second is not None:
        lead += f" The next best, {WHO[second]}, manages {big(cand[second])}."
    notes = []
    if "Memory off" in cand and best != "Memory off":
        notes.append(("It needs its memory" if cand["Memory off"] < cand[best] / 2 else "Memory makes little difference",
                      f"Trained on the same clips as the return-data model but shown only the last 4 frames, the model gets "
                      f"{big(cand['Memory off'])} right."))
    loss = [cand[l] for l in ("Tracking loss", "Data + loss") if l in cand]
    if loss and best not in ("Tracking loss", "Data + loss"):
        notes.append(("Knowing is not drawing", f"The tracking loss trains a model to say where hidden objects are. With it, "
                      f"{most(max(loss))} of candles come back right."))
    notes_html = "".join(f"<div><h3>{e(a)}</h3><p>{e(b)}</p></div>" for a, b in notes)
    events = next(iter(models.values()))["candle"]["events"]
    ball = max((models[l]["ball"]["correct"] for l, _ in RP.FIXES if l in models), default=None)
    longer = ""
    ball_said = "" if ball is None else f" With memory on, {most(ball)} of ball returns are drawn correctly."
    if 'id="longer"' in improved:
        longer = ' Longer training <a href="#longer">brings it back more often</a>.'
    ball_title = "The ball is still lost." if ball is not None and ball < 0.05 else "The ball is harder."
    further = ' The map memory from the live game is compared further down, under <a href="#improvements">our improvements</a>.' if improved else ""
    return f"""<section class="block" id="results"><h2>Which model remembers the candle?</h2>
<p class="intro">{e(lead)}</p>
<div class="chart">{outcome_chart(models, n)}</div>
<p class="note">{events:,.0f} candle returns {"per seed" if n > 1 else "per model"}, in clips where the camera turns away for 4 to 24 frames. {e(say(name))}.{further}</p>
<div class="notes">{notes_html}</div></section>

<section class="block split" id="ball"><div><h2>{e(ball_title)}</h2>
<p class="intro">A candle only burns down. The ball keeps moving while it is hidden, so the model has to work out where it went.{e(ball_said)}{longer}</p>
<p class="intro">The models also draw balls that are not there.</p></div>
<div><h3>Ghost balls</h3><p class="sub">How often a ball is drawn while the real one is off screen. Lower is better. {e(say(name))}.</p>
{ghost_chart(models, n)}</div></section>{improved}"""


def fixes(results):
    """{setting: runs}, the longer ones included: results/weighted_loss.json, or the map alone from results/map_memory.json."""
    out, f = {}, Path(results) / "weighted_loss.json"
    if f.exists():
        for r in json.loads(f.read_text())["runs"].values():
            out.setdefault(r["setting"], []).append(r)
    elif (Path(results) / "map_memory.json").exists():
        for r in json.loads((Path(results) / "map_memory.json").read_text())["runs"].values():
            if r["world"] == "small" and r["memory"] and not r["aux"] and not r["reach"] and r["train_file"] == "train_ret50" \
                    and r["core"] in ("gru", "map"):
                out.setdefault("original" if r["core"] == "gru" else "map", []).append(r)
    return out


def fixes_view(results):
    """The improvements on the harder test, where the camera wanders. "" without results for them."""
    saved = fixes(results)
    found = {k: saved[k] for k in FIXES if k in saved}
    if "original" not in found or len(found) < 2:
        return ""
    def shares(runs, key):
        v = {k: [r["scores"][key][k] for r in runs] for k in E.OUTCOMES}
        return {k: float(np.mean(x)) for k, x in v.items()}, {k: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0 for k, x in v.items()}
    models = {}
    for k, runs in found.items():
        mean, sd = shares(runs, "test/rollout/candle")
        models[FIXES[k][0]] = {"candle": mean, "sd": {"candle": sd}}
    seeds = sorted({r["seed"] for r in found["original"]})
    first, best = models[FIXES["original"][0]]["candle"]["correct"], max(models, key=lambda m: models[m]["candle"]["correct"])
    events = found["original"][0]["scores"]["test/rollout/candle"]["events"]
    ball = {k: shares(runs, "test/teacher_forced/ball")[0]["correct"] for k, runs in found.items()}
    top = max(ball, key=ball.get)
    long = {k: saved[v] for k, v in LONGER.items() if k in found and v in saved}
    notes, after = [], ""
    if "original" in long and "weighted" in found:
        slow, fast = shares(long["original"], "test/rollout/candle")[0]["correct"], models[FIXES["weighted"][0]]["candle"]["correct"]
        if first < slow < fast:
            notes.append(("The weighted loss gets there sooner", f"With it, the return-data model gets {big(fast)} of candles right. "
                          f"Without it, three times the training gets the model to {big(slow)}."))
    if ball[top] >= 0.02:
        title = "The ball starts to come back"
        said = (f"Shown the real frames at every step, the return-data model draws {big(ball['original'])} of ball returns correctly. "
                f"With {FIXES[top][0].lower()} it is {big(ball[top])}.")
        late = {k: shares(runs, "test/teacher_forced/ball")[0]["correct"] for k, runs in long.items()}
        if "original" in late and len(late) > 1 and max(late.values()) > ball[top]:
            title, most = "Longer training brings the ball back", max((k for k in late if k != "original"), key=late.get)
            said += f" After three times the training, the return-data model gets {big(late['original'])} and {FIXES[most][0].lower()} gets {big(late[most])}."
        notes.append((title, said))
    if long and notes:
        seen = sorted({r["seed"] for runs in long.values() for r in runs})
        after = f'<p class="note">The longer runs are {f"seed {seen[0]} only" if len(seen) == 1 else f"the mean of seeds {listing(seen)}"}.</p>'
    notes = "".join(f"<div><h3>{e(a)}</h3><p>{e(b)}</p></div>" for a, b in notes)
    notes = f'<div class="notes{" one" if notes.count("<h3>") == 1 else ""}"{' id="longer"' if after else ''}>{notes}</div>{after}' if notes else ""
    count = {2: "One improvement helps", 3: "Two improvements help", 4: "Two improvements help"}[len(found)]
    return f"""

<section class="block" id="improvements"><h2>{e(count)} it remember.</h2>
<p class="intro">For the candle scores above, the camera turned away once and came back. Here it wanders at random, which is much harder: the same
return-data model gets {big(first)} of candles right. {e(best)} gets {big(models[best]["candle"]["correct"])}.</p>
<div class="chart">{outcome_chart(models, len(seeds), {label: how for label, how in FIXES.values()})}</div>
<p class="note">{events:,.0f} candle returns per seed on the test clips. Mean of seeds {listing(seeds)}.</p>{notes}</section>"""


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
        heads = "".join(f'<th>{e(c["label"])}<span class="sub">{e(c["note"])}</span></th>' for c in r["columns"])
        body = "".join(f'<tr><td>{e(clip_name(x))}<span class="sub">back at frame {x["t"]}</span></td>'
                       + "".join(f"<td>{mark(o)}</td>" for o in x["outcomes"]) + "</tr>" for x in r["rows"])
        panels += (f'<section role="tabpanel" id="p-{k}" aria-labelledby="t-{k}" {"" if i == 0 else "hidden"}>'
                   f'<div class="about"><h3>{e(q)}</h3><p>{e(what(r))}</p>'
                   f'<h4>What to look for</h4><p>{e(look_for(r) + extra.get(k, lambda r: "")(r))}</p>'
                   f'<h4>What each model drew when the {e(r["object"])} came back</h4><div class="scroll"><table class="m">'
                   f'<tr><th></th>{heads}</tr>{body}</table></div></div>'
                   f'<figure class="gif"><img src="assets/{e(r["gif"])}" alt="{e(q)}: replay" loading="{"eager" if i == 0 else "lazy"}">'
                   f'<figcaption>Loops, and pauses for 1.5 seconds at each return.</figcaption></figure></section>')
    return tabs, panels


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------

CSS = """
:root{color-scheme:dark;--page:#000;--surface:#161618;--raised:#2a2a2d;--ink:#f5f5f7;--ink2:#a1a1a6;--ink3:#86868b;--hair:#2c2c2e;
 --flame:#ffd9a0;--focus:#6aa9ff;--correct:#5fd389;--frozen:#3d8bfd;--missing:#5a5a5e;--wrong:#d13b3b;--edge:max(24px,calc((100vw - 1080px)/2))}
*{box-sizing:border-box} html{scroll-behavior:smooth;scroll-padding-top:72px;background:var(--page)}
body{margin:0;background:var(--page);color:var(--ink);font:17px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;-webkit-font-smoothing:antialiased}
a{color:inherit} p,h1,h2,h3,h4,ol,figure{margin:0} ol{padding:0;list-style:none}
:focus-visible{outline:2px solid var(--focus);outline-offset:3px;border-radius:6px}
.wrap{padding-inline:var(--edge)}
.topbar{position:fixed;inset:0 0 auto;z-index:5;transition:background-color .25s ease}
.topbar.scrolled{background:rgba(0,0,0,.72);-webkit-backdrop-filter:saturate(180%) blur(20px);backdrop-filter:saturate(180%) blur(20px)}
.topbar .in{height:52px;padding-inline:var(--edge);display:flex;align-items:center;gap:28px}
.topbar a{text-decoration:none} .brand{font-weight:600;margin-right:auto;white-space:nowrap}
.topbar nav{display:flex;gap:26px;font-size:14px;color:var(--ink2)} .topbar nav a{padding:6px 0} .topbar nav a:hover,.gh:hover{color:var(--ink)}
.gh{display:inline-flex;color:var(--ink2);padding:6px;margin-right:-6px} .gh svg{width:20px;height:20px;fill:currentColor}
h1{font-size:clamp(32px,4.6vw,60px);line-height:1.07;letter-spacing:-.022em;font-weight:650;max-width:17em;text-wrap:balance}
h2{font-size:clamp(30px,3.7vw,46px);line-height:1.1;letter-spacing:-.018em;font-weight:650;text-wrap:balance}
h3{font-size:21px;line-height:1.25;letter-spacing:-.008em;font-weight:600} h4{font-size:15px;font-weight:600;margin-top:24px}
.lede{font-size:clamp(17px,1.6vw,21px);line-height:1.4;color:var(--ink2);margin-top:14px;max-width:48em;text-wrap:pretty}
.intro{font-size:19px;line-height:1.45;color:var(--ink2);margin-top:16px;text-wrap:pretty}
.note,.sub{font-size:14px;line-height:1.45;color:var(--ink3)} .note{margin-top:18px} .note a:hover{color:var(--ink)}
.block{margin-top:clamp(96px,14vw,176px)} .block.first{margin-top:clamp(56px,8vw,112px)}

/* The opening: the page's scroll is the game's clock (play/scene.js) */
.pin{padding-top:84px} .scene.live{height:360vh} .scene.live .pin{position:sticky;top:0;height:100vh;height:100svh;min-height:520px;display:flex;flex-direction:column;
 justify-content:center;gap:clamp(16px,3.4vh,36px);padding-top:52px;overflow:hidden}
.pin canvas{display:block;align-self:center;width:min(100%,calc((100svh - 448px)*2.82));min-width:min(100%,620px);aspect-ratio:96/34;
 -webkit-mask-image:linear-gradient(90deg,transparent,#000 9%,#000 91%,transparent);mask-image:linear-gradient(90deg,transparent,#000 9%,#000 91%,transparent)}
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:28px} .scene:not(.live) .steps{margin-top:40px}
.steps p{color:var(--ink2);font-size:16px;line-height:1.42;margin-top:4px}
.live .steps li{padding-top:14px;position:relative;transition:color .3s ease} .live .steps li:not(.on),.live .steps li:not(.on) p{color:#77777c}
.live .steps li::before,.live .steps li::after{content:"";position:absolute;inset:0 0 auto;height:2px;border-radius:1px;background:var(--hair)}
.live .steps li::after{background:var(--flame);transform:scaleX(var(--done,0));transform-origin:left}

/* The four outcomes, and the mark each keeps through the page */
.answers{display:grid;grid-template-columns:repeat(4,1fr);gap:20px;margin-top:40px}
.answers canvas{display:block;width:100%;border-radius:14px;margin-bottom:16px} .answers p{color:var(--ink2);font-size:15px;line-height:1.42;margin-top:4px}
.mark{display:inline-flex;align-items:center;gap:8px;white-space:nowrap} .mark i{flex:none;width:11px;height:11px;border-radius:50%}
.answers .mark{font-size:19px;font-weight:600}
.o-correct{background:var(--correct);color:#04240f} .o-frozen{background:var(--frozen);color:#fff} .o-wrong{background:var(--wrong);color:#fff}
.o-missing,.o-not-scored{box-shadow:inset 0 0 0 1.5px var(--missing);color:var(--ink2)}

/* Charts */
.chart{margin-top:44px} .key{display:flex;flex-wrap:wrap;gap:6px 22px;font-size:14px;color:var(--ink2);padding-bottom:10px;margin-left:324px}
.value-head{margin-left:auto}
.row{display:grid;grid-template-columns:300px 1fr 64px;gap:24px;align-items:center;padding:14px 0;border-top:1px solid var(--hair)}
.who b{font-weight:600;display:block} .who span{display:block;font-size:14px;line-height:1.35;color:var(--ink3)}
.stack{display:flex;gap:2px;height:34px} .stack i{flex:0 1 0;min-width:4px;border-radius:5px;font:600 13px/34px system-ui,-apple-system,"Segoe UI",sans-serif;
 padding-left:10px;overflow:hidden;white-space:nowrap} .stack i:empty{padding:0}
.value{text-align:right;font-weight:600;font-variant-numeric:tabular-nums} .value-head{font-size:14px}
.row.slim{grid-template-columns:120px 1fr 56px;gap:16px;padding:9px 0;border:0} .slim .who b{font-size:15px;font-weight:500}
.track{height:14px;border-radius:4px;background:var(--surface)} .track i{display:block;height:100%;border-radius:4px;background:#c7c7cc}
.notes{display:grid;grid-template-columns:1fr 1fr;gap:48px;margin-top:64px} .notes p{color:var(--ink2);margin-top:8px;max-width:30em} .notes.one{grid-template-columns:1fr} .notes.one p{max-width:none}
.split{display:grid;grid-template-columns:1fr 1fr;gap:64px;align-items:start} .split .sub{margin:6px 0 16px} .split .intro{font-size:17px}
details{margin-top:14px} summary{cursor:pointer;color:var(--ink2);font-size:14px;width:max-content} summary:hover{color:var(--ink)}
.scroll{overflow-x:auto} table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
table.t{margin-top:12px} th,td{padding:8px 18px 8px 0;border-bottom:1px solid var(--hair);text-align:left;white-space:nowrap;vertical-align:top;font-weight:400}
th{color:var(--ink2);font-weight:600}
[data-tip]{cursor:pointer}
.tip{position:fixed;z-index:6;pointer-events:none;background:var(--raised);color:var(--ink);font-size:13px;line-height:1.35;padding:7px 11px;border-radius:8px;
 box-shadow:0 6px 24px rgba(0,0,0,.6)}

/* Replays */
[role=tablist]{display:flex;gap:2px;padding:4px;margin-top:32px;border-radius:999px;background:var(--surface);overflow-x:auto;scrollbar-width:none}
[role=tab]{flex:1 0 auto;text-align:center;font:inherit;font-size:14px;background:none;border:0;border-radius:999px;padding:7px 16px;color:var(--ink2);cursor:pointer;white-space:nowrap}
[role=tab]:hover{color:var(--ink)} [role=tab][aria-selected=true]{color:var(--ink);background:#3a3a3d} [role=tab]:focus-visible{border-radius:999px;outline-offset:-2px}
[role=tabpanel]{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.12fr);gap:48px;margin-top:36px;align-items:start} [role=tabpanel][hidden]{display:none}
@media (min-width:1001px){.about{position:sticky;top:84px}} .about>p{color:var(--ink2);font-size:16px;margin-top:8px} table.m{margin-top:8px;width:100%} table.m td,table.m th{padding-right:12px} table.m .sub{display:block;font-size:12.5px;font-weight:400}
table.m .mark{gap:6px} table.m .mark i{width:9px;height:9px}
.gif img{display:block;width:100%;height:auto;border-radius:18px;background:#181818} .gif figcaption{font-size:14px;color:var(--ink3);margin-top:12px}
footer{margin-top:clamp(80px,11vw,140px);font-size:14px;color:var(--ink3)} footer a:hover{color:var(--ink)}
.foot{display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px 24px;border-top:1px solid var(--hair);padding:12px 0 14px}

@media (max-width:1000px){.key{margin-left:0} .value-head{display:none} .row:not(.slim){grid-template-columns:1fr 64px;gap:8px 16px} .row:not(.slim) .who{grid-column:1/-1}
 .split,[role=tabpanel]{grid-template-columns:minmax(0,1fr);gap:36px}}
@media (max-width:700px){.stack i{padding-left:6px;font-size:12px} .topbar nav{gap:16px} .topbar .in{gap:16px} .answers{grid-template-columns:1fr 1fr;gap:28px 14px} .notes{grid-template-columns:1fr;gap:32px;margin-top:48px}
 .live .steps{display:block} .live .steps li:not(.on){position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden} .scene:not(.live) .steps{grid-template-columns:1fr}
 .pin canvas{width:145vw;min-width:145vw} .intro{font-size:17px}}
@media (max-width:480px){.topbar nav{gap:11px;font-size:13px} .topbar .in{gap:10px;padding-inline:18px} .brand{font-size:15px}}
@media (max-width:411px){.topbar nav{gap:8px;font-size:12px} .topbar .in{gap:8px;padding-inline:14px} .brand{font-size:14px}}
@media (max-width:374px){.topbar nav{gap:6.5px;font-size:11.5px} .topbar .in{gap:7px;padding-inline:11px}}
@media (max-width:355px){.topbar nav a[href="#replays"]{display:none}}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto} *{transition:none!important}}
"""

JS = """
const bar = document.querySelector('.topbar');            // clear at the top, glass once the page scrolls
const onScroll = () => bar.classList.toggle('scrolled', scrollY > 4);
addEventListener('scroll', onScroll, {passive: true}); onScroll();
const tabs = [...document.querySelectorAll('[role=tab]')];             // replay tabs
function show(t) {
  tabs.forEach(x => { x.setAttribute('aria-selected', x === t); x.tabIndex = x === t ? 0 : -1; });
  document.querySelectorAll('[role=tabpanel]').forEach(p => p.hidden = p.id !== 'p-' + t.dataset.tab);
}
if (tabs.length) show(tabs[0]);
tabs.forEach((t, i) => {
  t.addEventListener('click', () => show(t));
  t.addEventListener('keydown', ev => {
    const k = {ArrowRight: 1, ArrowLeft: -1}[ev.key];
    if (k) { const n = tabs[(i + k + tabs.length) % tabs.length]; n.focus(); show(n); }
  });
});
const tip = document.querySelector('.tip');               // the exact number under the pointer, on every chart bar
addEventListener('pointermove', ev => {
  const on = ev.target.closest?.('[data-tip]');
  tip.hidden = !on;
  if (!on) return;
  tip.textContent = on.dataset.tip;
  tip.style.left = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8) + 'px';
  tip.style.top = ev.clientY - tip.offsetHeight - 12 + 'px';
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

STEPS = [("The camera watches", "A candle burns down and a ball bounces. The model predicts each next frame."),
         ("It looks away", "The candle is out of view but still burning. The model has to remember it."),
         ("It looks back", "The candle should be shorter now. The model has to draw it from memory.")]
PLAY_FILES = ("play.js", "play.css", "engine.js", "paint.js", "scene.js")


def play_version(out):
    """A short hash of the game's files, put on their links so a browser never mixes a cached script with new files."""
    d = Path(out) / "play"
    return hashlib.sha256(b"".join((d / n).read_bytes() for n in (*PLAY_FILES, "world.json"))).hexdigest()[:10]


def play_section(out):
    """The Play section, when the demo is exported into out/play (scripts/export_demo.py); "" otherwise."""
    f = Path(out) / "play" / "world.json"
    if not f.exists():
        return ""
    spec = json.loads(f.read_text())
    if spec["scoring"]["version"] != E.SCORING_VERSION:
        raise SystemExit(f"{f} was exported with scoring version {spec['scoring']['version']}, the code has "
                         f"{E.SCORING_VERSION}: run scripts/export_demo.py again")
    for name in (*PLAY_FILES, *(m["file"] for m in spec["models"])):
        if not (f.parent / name).exists():
            raise SystemExit(f"missing demo file {f.parent / name}")
    return """<section class="block" id="play-it"><h2>Turn the camera yourself.</h2>
<p class="intro">Two of the trained models run in your browser next to the real game. They watch it for the first 16 frames, then draw
every frame on their own. Look away from the candle, look back, and see which one still has it. It opens with the return-data model
next to the same one with a map memory, which keeps a place for everything the camera can reach.</p>
<div id="play" class="pl" data-world="play/world.json"></div></section>
"""


def build(runs, out="docs", seeds=SEEDS, replay_seed=None, base_url=BASE_URL, results=None):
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

    improved = fixes_view(results) if results else ""
    results = results_view(models, scope, len(avail), improved)
    steps = "".join(f'<li{" class=on" if i == 0 else ""}><h3>{e(t)}</h3><p>{e(d)}</p></li>' for i, (t, d) in enumerate(STEPS))
    lede = ("When the camera looks away from an object and then back, does the world model redraw it where it really is "
            "now, freeze it where it was, or lose it?")
    first_still = next((p for r in index["replays"] for p in r["stills"]), index["replays"][0]["gif"])
    play = play_section(out)                                     # comes before the results when the demo is exported
    canvas = lambda attrs: f"<canvas {attrs}></canvas>" if play else ""       # painted by play/scene.js, from the game's own code
    answers = "".join("<figure>" + canvas(f'data-case="{o}" aria-hidden="true"')
                      + f"<figcaption>{mark(o)}<p>{e(MEANS[o])}</p></figcaption></figure>" for o in E.OUTCOMES)
    world = canvas('role="img" aria-label="The game world. The camera turns away from a burning candle and then back; '
                   'meanwhile the candle has burned lower."')
    v = play_version(out) if play else ""
    whose = f"These models were trained with seed {index['seed']}."
    if play and json.loads((out / "play" / "world.json").read_text()).get("seed") == index["seed"]:
        whose = "These are the same models as in the live game."
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Frozen World</title>
<meta name="description" content="{e(lede)}">
<meta property="og:title" content="Frozen World"><meta property="og:description" content="{e(lede)}">
<meta property="og:type" content="website"><meta property="og:url" content="{e(base_url)}/">
<meta property="og:image" content="{e(base_url)}/assets/{e(first_still)}"><meta name="twitter:card" content="summary_large_image">
<meta name="theme-color" content="#000000"><link rel="icon" href="{ICON}">{f'<link rel="stylesheet" href="play/play.css?v={v}">' if play else ""}
<style>{CSS}</style></head><body>
<div class="topbar"><div class="in"><a class="brand" href="#top">Frozen World</a><nav aria-label="Sections">{'<a href="#play-it">Play</a>' if play else ""}<a href="#results">Results</a>{'<a href="#improvements">Improvements</a>' if improved else ""}<a href="#replays">Replays</a></nav>
<a class="gh" href="{REPO_URL}" target="_blank" rel="noopener" aria-label="Code on GitHub (opens in a new tab)" title="Code on GitHub">{GITHUB}</a></div></div>
<main id="top">
<div class="scene{" live" if play else ""}"><div class="pin">
<header class="wrap"><h1>When the camera looks away, does the world keep going?</h1>
<p class="lede">A neural world model predicts a 2D game frame by frame. Whatever leaves the view exists only in its memory.</p></header>
{world}
<ol class="steps wrap">{steps}</ol></div></div>

<section class="wrap block first" id="answers"><h2>What does the model draw?</h2>
<p class="intro">The moment the candle is back on screen is a return. Each one is checked against the real game.</p>
<div class="answers">{answers}</div>{'<p class="note">Drawn by the game to show each case. The replays below show what the models really drew.</p>' if play else ""}</section>

<div class="wrap">{play}
{results}

<section class="block" id="replays"><h2>Watch what they drew.</h2>
<p class="intro">The real game next to each model, frame by frame. {e(whose)}</p>
<div role="tablist" aria-label="Replays">{tabs}</div>{panels}</section>
</div></main>
<footer class="wrap"><div class="foot"><span>Deep Learning, Fall 2026, Project 3</span><a href="{REPO_URL}" target="_blank" rel="noopener">Code and full results on GitHub</a></div></footer>
<div class="tip" hidden></div>
<script>{JS}</script>{"".join(f'<script type="module" src="play/{f}?v={v}"></script>' for f in ("scene.js", "play.js")) if play else ""}</body></html>"""
    out.mkdir(parents=True, exist_ok=True)
    (out / ".nojekyll").write_text("")
    (out / "index.html").write_text(page)
    return out / "index.html"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="folder with every seed's runs (each holding results.json)")
    ap.add_argument("--out", default="docs", help="site folder; replays are read from <out>/assets")
    ap.add_argument("--replay-seed", type=int, default=None, help="which replays_s{seed}.json to show (default: the only/last one)")
    ap.add_argument("--results", default="results", help="folder with weighted_loss.json or map_memory.json, for the fixes")
    ap.add_argument("--base-url", default=BASE_URL, help="public address, for link previews")
    a = ap.parse_args()
    page = build(a.runs, a.out, replay_seed=a.replay_seed, base_url=a.base_url, results=a.results)
    info = collect(a.runs)
    print(f"wrote {page} ({page.stat().st_size / 1e3:.0f} KB); "
          + ", ".join(f"seed {s}: {i['status']}" for s, i in info.items()))


if __name__ == "__main__":
    main()
