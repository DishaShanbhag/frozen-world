"""Report figures and tables for the loss part, over every seed that exists. No training.

Steps
  1. merge: unzip the team results into --team, copy seed-1 results.json files into the same
     layout (runs/, runs_reach/, runs_redraw/, runs_still/), merge knowledge.json files by key
     (an existing key is never overwritten; a clash with different content is reported).
  2. list the seeds found for each setting.
  3. figures (PDF + PNG, 300 dpi, 3.3 in wide, no titles) and results/loss_tables.md.

  python scripts/loss_figures.py --zip ../frozen_world_results.zip \
      --seed1-runs ../seed1_all_runs --seed1-knowledge ../seed1_knowledge_out \
      --team ../team_results --data ../data_full --out results
"""

import argparse
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frozen_world import report as R  # noqa: E402

FOLDERS = ("runs", "runs_reach", "runs_redraw", "runs_still")
SPLIT = "test/teacher_forced"
WIDTH = 3.3
OUTCOME_LINES = (("correct", "% correct"), ("missing", "% missing"), ("frozen", "% frozen"))
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
                     "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42})


# ----------------------------------------------------------------------------
# Merge
# ----------------------------------------------------------------------------

def _safe_extract(zf, dest):
    dest = dest.resolve()
    for m in zf.infolist():
        p = (dest / m.filename).resolve()
        if dest not in p.parents and p != dest:
            raise ValueError(f"unsafe path in zip: {m.filename}")
    zf.extractall(dest)


def _find_root(base):
    """The folder that holds runs/ (the zip may wrap everything in a top folder)."""
    for p in [base, *sorted(q for q in base.rglob("*") if q.is_dir())]:
        if (p / "runs").is_dir():
            return p
    return base


def merge_knowledge(sources, dest):
    """Merge knowledge.json files by key; never overwrite. Returns (merged, clashes)."""
    merged = json.loads(dest.read_text()) if dest.exists() else {}
    clashes = []
    for src in sources:
        for k, v in json.loads(Path(src).read_text()).items():
            if k not in merged:
                merged[k] = v
            elif merged[k] != v:
                clashes.append((k, str(src)))
    dest.write_text(json.dumps(merged, indent=1, sort_keys=True))
    return merged, clashes


def merge(zip_path, seed1_runs, seed1_knowledge, team):
    team = Path(team)
    team.mkdir(parents=True, exist_ok=True)
    if zip_path:
        with zipfile.ZipFile(zip_path) as zf:
            _safe_extract(zf, team / "_unzipped")
        root = _find_root(team / "_unzipped")
        for f in FOLDERS:
            if (root / f).is_dir():
                shutil.copytree(root / f, team / f, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("model.pt", "*.npz"))
        knowledge_srcs = sorted(root.rglob("knowledge.json"))
    else:
        knowledge_srcs = []

    copied, kept = [], []
    # seed1_all_runs holds plain runs (runs/ layout); seed1_knowledge_out holds all four folders
    pairs = [(p, "runs") for p in sorted(Path(seed1_runs).glob("*/results.json"))]
    for f in FOLDERS:
        pairs += [(p, f) for p in sorted((Path(seed1_knowledge) / f).glob("*/results.json"))]
    for src, folder in pairs:
        dst = team / folder / src.parent.name / "results.json"
        if dst.exists():
            if json.loads(dst.read_text())["scores"] != json.loads(src.read_text())["scores"]:
                kept.append(f"{folder}/{src.parent.name} (kept existing; {src} differs)")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(f"{folder}/{src.parent.name}")
    knowledge_srcs += sorted(Path(seed1_knowledge).rglob("knowledge.json"))
    merged, clashes = merge_knowledge(knowledge_srcs, team / "knowledge.json")
    return {"copied": copied, "kept": kept, "knowledge_sources": [str(s) for s in knowledge_srcs],
            "knowledge_keys": len(merged), "knowledge_clashes": clashes}


# ----------------------------------------------------------------------------
# Seeds per setting
# ----------------------------------------------------------------------------

def _setting(name):
    return re.sub(r"_s\d+", "_s*", name)


def _seed(name):
    m = re.search(r"_s(\d+)", name)
    return int(m.group(1)) if m else None


def seeds_per_setting(team):
    team = Path(team)
    table = {}
    for f in FOLDERS:
        for p in sorted((team / f).glob("*/results.json")):
            table.setdefault(f"{f}/{_setting(p.parent.name)}", set()).add(_seed(p.parent.name))
    know = json.loads((team / "knowledge.json").read_text()) if (team / "knowledge.json").exists() else {}
    for k in know:
        table.setdefault(f"knowledge.json:{_setting(k)}", set()).add(_seed(k))
    return {k: sorted(v) for k, v in sorted(table.items())}


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def _save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.02,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
        paths.append(p)
    plt.close(fig)
    return paths


def _ms(v):
    v = np.asarray(v, dtype=float)
    return (float(v.mean()) if len(v) else float("nan"),
            float(v.std(ddof=1)) if len(v) > 1 else float("nan"))


def fig_loss_sweep(team, out_dir):
    runs = R.load_runs(Path(team) / "runs")
    rows = R.loss_sweep_rows(runs, SPLIT)
    # missing is not in loss_sweep_rows' metrics: compute it from the same runs, same filter
    plain = [r for r in runs if not r["run"].get("reach") and r["run"].get("core", "gru") == "gru"]
    for row in rows:
        rs = [r for r in plain if r["run"]["memory"] and r["run"]["train_file"] == "train_ret50"
              and np.isclose(r["run"]["aux"], row["aux"])]
        assert sorted(r["run"]["seed"] for r in rs) == row["seeds"]
        row["missing"], row["missing_std"] = _ms([100 * r["scores"][SPLIT][row["object"]]["missing"] for r in rs])

    x = np.arange(len(R.SWEEP_AUX))
    colors = {"correct": R.COLORS["correct"], "missing": "#616161", "frozen": R.COLORS["frozen"],
              "false_alarm": "#6a1b9a"}
    markers = {"correct": "o", "missing": "s", "frozen": "^"}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.75), sharey=True)
    for ax, obj in zip(axes, ("candle", "ball")):
        rr = [r for r in rows if r["object"] == obj]
        for m, label in OUTCOME_LINES:
            mean = np.array([r[m] for r in rr]); std = np.nan_to_num(np.array([r[m + "_std"] for r in rr]))
            ax.plot(x, mean, marker=markers[m], ms=3, color=colors[m], label=label)
            ax.fill_between(x, mean - std, mean + std, color=colors[m], alpha=0.18, lw=0)
        fa = np.array([r["false_alarm"] for r in rr])
        ax.plot(x, fa, ls="--", lw=0.7, color=colors["false_alarm"], label="% false alarm")
        few = [(xi, len(r["seeds"])) for xi, r in zip(x, rr) if len(r["seeds"]) < 3]
        for xi, n in few:
            ax.annotate(f"n={n}", (xi, 103), ha="center", va="bottom", fontsize=5.5, color="#424242",
                        annotation_clip=False)
        ax.text(0.97, 0.6, obj, transform=ax.transAxes, fontsize=7, fontweight="bold", ha="right", va="center")
        ax.set_xticks(x, [f"{a:g}" for a in R.SWEEP_AUX])
        ax.set_xlabel("aux weight")
        ax.set_ylim(-3, 103)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% of return events")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.6, columnspacing=0.9)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    return _save(fig, out_dir, "fig_loss_sweep"), rows


KNOWS_GROUPS = (
    ("aux 0", r"^mem1_aux0_train_ret50_s(\d+)$"),
    ("aux 1", r"^mem1_aux1_train_ret50_s(\d+)$"),
    ("aux 1 +\nreach redraw", r"^mem1_aux1_train_ret50_s(\d+)_reach_redraw$"),
    ("aux 1 trained\nwith reach", r"^runs_reach/mem1_aux1_train_ret50_reach_s(\d+)$"),
)


def knows_rows(team, obj="candle"):
    know = json.loads((Path(team) / "knowledge.json").read_text())
    rows = []
    for label, pat in KNOWS_GROUPS:
        ks = sorted((k for k in know if re.match(pat, k)), key=_seed)
        e = [know[k][obj] for k in ks]
        row = {"group": label.replace("\n", " "), "keys": ks, "seeds": [_seed(k) for k in ks]}
        for name, vals in (("probe_px", [x["probe"]["median_px"] for x in e]),
                           ("last_seen_px", [x["last_seen"]["median_px"] for x in e]),
                           ("constant_px", [x["constant"]["median_px"] for x in e]),
                           ("correct", [100 * x["correct"] for x in e]),
                           ("missing", [100 * x["missing"] for x in e])):
            row[name], row[name + "_std"] = _ms(vals)
        rows.append(row)
    return rows


def fig_knows_vs_draws(team, out_dir):
    rows = knows_rows(team)
    x = np.arange(len(rows))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(WIDTH, 2.6), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1], "hspace": 0.12})
    mean = np.array([r["probe_px"] for r in rows]); std = np.nan_to_num([r["probe_px_std"] for r in rows])
    a1.bar(x, mean, yerr=std, width=0.55, color="#5c6bc0", capsize=2, error_kw={"lw": 0.7})
    ls_ = np.nanmean([r["last_seen_px"] for r in rows]); cst = np.nanmean([r["constant_px"] for r in rows])
    a1.axhline(ls_, ls="--", lw=0.8, color="#c62828")
    a1.axhline(cst, ls=":", lw=0.9, color="#424242")
    a1.text(len(rows) - 0.5, ls_, f"last seen ({ls_:.1f})", ha="right", va="bottom", fontsize=5.5, color="#c62828")
    a1.text(len(rows) - 0.5, cst, f"constant guess ({cst:.1f})", ha="right", va="bottom", fontsize=5.5,
            color="#424242")
    a1.set_ylabel("probe median\nerror (px)")
    a1.set_ylim(0, max(ls_, np.nanmax(mean + std)) * 1.2)
    mean = np.array([r["correct"] for r in rows]); std = np.nan_to_num([r["correct_std"] for r in rows])
    a2.bar(x, mean, yerr=std, width=0.55, color=R.COLORS["correct"], capsize=2, error_kw={"lw": 0.7})
    for xi, m, sd in zip(x, mean, std):
        a2.text(xi, m + sd + 2, f"{m:.1f}", ha="center", va="bottom", fontsize=5.5)
    a2.set_ylabel("% drawn\ncorrect")
    a2.set_ylim(0, 100)
    a2.set_xticks(x, [g[0] for g in KNOWS_GROUPS])
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
        ax.set_axisbelow(True)
    for xi, r in zip(x, rows):
        if len(r["seeds"]) < 3:
            a1.annotate(f"n={len(r['seeds'])}", (xi, 0), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=5.5, color="white")
    fig.align_ylabels((a1, a2))
    return _save(fig, out_dir, "fig_knows_vs_draws"), rows


def fig_gallery_candle(run0, run1, data_file, out_dir, n_events=3, seed=0, n_clips=None, require_aux0=None,
                       device="cpu"):
    """Candle return events where the aux 1 model draws nothing (missing), picked with a seeded RNG.

    Rows: aux 0 and aux 1 models on the same events. Per event: input t-1 (RGB), predicted candle
    channel at t, true candle channel at t. require_aux0: also require this aux 0 outcome (or None).
    """
    import torch
    from frozen_world import dataset as D, evaluate as E
    from frozen_world.probe import scored_pass, subset
    from frozen_world.render import render

    obj = "candle"
    ch = E.OBJECTS[obj][0]
    states, cfg, _ = D.load(data_file)
    states = subset(states, n_clips)
    res, models = {}, {}
    for tag, rd in (("aux 0", run0), ("aux 1", run1)):
        models[tag], _ = R.load_model(rd, device)
        res[tag] = scored_pass(models[tag], states, cfg, device)[0][obj]
        models[tag] = models[tag].cpu()
    key = lambda r: {(int(c), int(t)): o for c, t, o in zip(r["clip"], r["t"], r["outcome"])}
    k0, k1 = key(res["aux 0"]), key(res["aux 1"])
    cand = sorted(ct for ct, o in k1.items() if o == "missing" and (require_aux0 is None or k0.get(ct) == require_aux0))
    rng = np.random.default_rng(seed)
    pick = [cand[i] for i in sorted(rng.choice(len(cand), min(n_events, len(cand)), replace=False))]
    ev_all = E.find_events(states, cfg, obj)
    ev = R._match_events(ev_all, [c for c, _ in pick], [t for _, t in pick])
    tru = render(E._event_frames(states, ev, obj, "true"), cfg)[:, 0, ch]
    clips = sorted({c for c, _ in pick})
    sb = {k: torch.as_tensor(v[clips]) for k, v in states.items()}
    real = render(sb, cfg, "cpu").cpu()
    preds = {}
    with torch.no_grad():
        for tag, m in models.items():
            preds[tag] = torch.sigmoid(m(real, sb["action"])[0].float()).cpu()

    cols = 3 * len(pick)
    fig, axes = plt.subplots(2, cols, figsize=(WIDTH, 1.0), squeeze=False,
                             gridspec_kw={"wspace": 0.06, "hspace": 0.06})
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)

    def show(ax, img):
        img = img.clamp(0, 1).numpy()
        ax.imshow(img.transpose(1, 2, 0) if img.ndim == 3 else img, cmap="gray", vmin=0, vmax=1,
                  interpolation="nearest")

    info = []
    for j, (c, t) in enumerate(pick):
        b = clips.index(c)
        for i, tag in enumerate(("aux 0", "aux 1")):
            a = axes[i, 3 * j: 3 * j + 3]
            show(a[0], real[b, t - 1])
            show(a[1], preds[tag][b, t - 1, ch])
            show(a[2], tru[j])
            if i == 0:
                for ax, lab in zip(a, ("input t-1", "pred t", "true t")):
                    ax.set_title(lab, fontsize=4.6, pad=1.5)
                a[1].text(0.5, 1.45, f"event {j + 1} (gap {int(ev['gap'][j])})", transform=a[1].transAxes,
                          ha="center", fontsize=5.5)
        info.append({"clip": c, "t": t, "gap": int(ev["gap"][j]), "aux0": k0[(c, t)], "aux1": k1[(c, t)]})
    for i, tag in enumerate(("aux 0", "aux 1")):
        axes[i, 0].set_ylabel(tag, fontsize=6.5)
    meta = {"events": info, "candidates": len(cand), "aux1_missing_total": sum(o == "missing" for o in k1.values()),
            "events_total": len(k1), "seed": seed, "require_aux0": require_aux0,
            "clips": len(states["action"]), "runs": [str(run0), str(run1)]}
    return _save(fig, out_dir, "fig_gallery_candle"), meta


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------

def _f(m, s):
    return f"{m:.1f} ± {s:.1f}" if np.isfinite(s) else (f"{m:.1f}" if np.isfinite(m) else "–")


# ----------------------------------------------------------------------------
# Outcome and pixel tables over the main grid
# ----------------------------------------------------------------------------

GRID = [(mem, aux, ret) for mem in (True, False) for aux in (0.0, 1.0) for ret in ("train_ret00", "train_ret50")]
SWEEP_EXTRA = [(True, 0.1, "train_ret50"), (True, 10.0, "train_ret50")]
PIXEL_CHANNELS = ("ball", "candle", "scenery")


def _plain(runs):
    return [r for r in runs if not r["run"].get("reach") and r["run"].get("core", "gru") == "gru"]


def _select(runs, mem, aux, train_file):
    return sorted((r for r in runs if bool(r["run"]["memory"]) == mem and np.isclose(r["run"]["aux"], aux)
                   and r["run"]["train_file"] == train_file), key=lambda r: r["run"]["seed"])


def _label(mem, aux, train_file):
    return f"{'on' if mem else 'off'} | {aux:g} | {int(train_file[-2:])}%"


def outcome_rows(team, settings, split):
    """Per setting and object: mean and std over seeds of % correct, missing, frozen and false alarm."""
    runs = _plain(R.load_runs(Path(team) / "runs"))
    rows = []
    for setting in settings:
        rs = _select(runs, *setting)
        for obj in ("candle", "ball"):
            row = {"setting": setting, "object": obj, "seeds": [r["run"]["seed"] for r in rs]}
            for m in ("correct", "missing", "frozen", "false_alarm"):
                row[m], row[m + "_std"] = _ms([100 * r["scores"][split][obj][m] for r in rs])
            rows.append(row)
    return rows


def pixel_rows(team, aux_values=R.SWEEP_AUX):
    """Memory on, 50% returns: pixel MSE x 1e4 per channel, teacher forced and rollout."""
    runs = _plain(R.load_runs(Path(team) / "runs"))
    rows = []
    for aux in aux_values:
        rs = _select(runs, True, aux, "train_ret50")
        row = {"aux": aux, "seeds": [r["run"]["seed"] for r in rs]}
        for split in ("test/teacher_forced", "test/rollout"):
            for ch in PIXEL_CHANNELS:
                row[(split, ch)] = _ms([1e4 * r["scores"][split]["pixel_mse"][ch] for r in rs])
        rows.append(row)
    return rows


def _fa(m, s):
    return f"{m:.2f} ± {s:.2f}" if np.isfinite(s) else f"{m:.2f}"


def outcome_md(rows):
    L = ["| object | memory | aux | returns | seeds | % correct | % missing | % frozen | % false alarm |",
         "|---|---|---|---|---|---|---|---|---|"]
    for obj in ("candle", "ball"):
        for r in (r for r in rows if r["object"] == obj):
            L.append(f"| {obj} | {_label(*r['setting'])} | {', '.join(map(str, r['seeds'])) or '–'} | "
                     f"{_f(r['correct'], r['correct_std'])} | {_f(r['missing'], r['missing_std'])} | "
                     f"{_f(r['frozen'], r['frozen_std'])} | {_fa(r['false_alarm'], r['false_alarm_std'])} |")
    return L


def grid_md(team):
    L = ["", "## Main grid, teacher forced", "",
         "Test set, `test/teacher_forced`, plain runs (no reach, gru memory). Memory {on, off} × aux {0, 1} × "
         "return clips in training {0%, 50%}.", ""]
    L += outcome_md(outcome_rows(team, GRID, "test/teacher_forced"))
    L += ["", "## Main grid and aux sweep, free running", "",
          "Test set, `test/rollout` (the model runs on its own predictions after the context frames). "
          "The 8 main-grid settings plus aux 0.1 and 10 with memory on and 50% return clips.", ""]
    L += outcome_md(outcome_rows(team, GRID + SWEEP_EXTRA, "test/rollout"))
    L += ["", "## Pixel MSE per channel", "",
          "Memory on, 50% return clips. Mean squared error per pixel of each rendered channel, × 1e4, "
          "on the test set.", "",
          "| aux | seeds | " + " | ".join(f"{ch} (TF)" for ch in PIXEL_CHANNELS) + " | "
          + " | ".join(f"{ch} (rollout)" for ch in PIXEL_CHANNELS) + " |",
          "|---|---|" + "---|" * (2 * len(PIXEL_CHANNELS))]
    for r in pixel_rows(team):
        cells = [_fa(*r[(split, ch)])
                 for split in ("test/teacher_forced", "test/rollout") for ch in PIXEL_CHANNELS]
        L.append(f"| {r['aux']:g} | {', '.join(map(str, r['seeds']))} | " + " | ".join(cells) + " |")
    L += ["", "TF: teacher forced (`test/teacher_forced`); rollout: free running (`test/rollout`)."]
    return L


def tables_md(seeds, merge_info, sweep, knows, gallery, team=None):
    L = ["# Loss figures: numbers behind each figure", "",
         f"All values are on `{SPLIT}`, mean ± sample std (ddof=1) over the seeds listed. "
         "With one seed only the value is shown. Shares are % of return events "
         "(false alarm: % of off-screen frames).", "",
         "## Seeds per setting", "", "| setting | seeds |", "|---|---|"]
    L += [f"| `{k}` | {', '.join(map(str, v))} |" for k, v in seeds.items()]
    if merge_info.get("knowledge_clashes"):
        L += ["", "knowledge.json key clashes (existing value kept): " +
              ", ".join(k for k, _ in merge_info["knowledge_clashes"])]
    L += ["", "## fig_loss_sweep", "", "Memory on, 50% return clips, plain runs (`report.loss_sweep_rows`).", "",
          "| object | aux | seeds | % correct | % missing | % frozen | % false alarm |", "|---|---|---|---|---|---|---|"]
    for obj in ("candle", "ball"):
        for r in (r for r in sweep if r["object"] == obj):
            L.append(f"| {obj} | {r['aux']:g} | {', '.join(map(str, r['seeds'])) or '–'} | "
                     f"{_f(r['correct'], r['correct_std'])} | {_f(r['missing'], r['missing_std'])} | "
                     f"{_f(r['frozen'], r['frozen_std'])} | "
                     + (f"{r['false_alarm']:.2f} ± {r['false_alarm_std']:.2f}" if np.isfinite(r['false_alarm_std'])
                        else f"{r['false_alarm']:.2f}") + " |")
    L += ["", "## fig_knows_vs_draws", "",
          "Candle, memory on, 50% return clips. From `knowledge.json`: probe = median px error of a linear "
          "probe on the memory; last seen / constant = the two reference guesses; % correct / % missing = "
          "what the decoder draws.", "",
          "| group | seeds | probe px | last seen px | constant px | % drawn correct | % missing |",
          "|---|---|---|---|---|---|---|"]
    for r in knows:
        L.append(f"| {r['group']} | {', '.join(map(str, r['seeds'])) or '–'} | "
                 + " | ".join(_f(r[k], r[k + '_std']) for k in ("probe_px", "last_seen_px", "constant_px",
                                                                  "correct", "missing")) + " |")
    L += ["", "Keys used: " + "; ".join(f"{r['group']}: " + ", ".join(f"`{k}`" for k in r["keys"]) for r in knows)]
    if gallery:
        L += ["", "## fig_gallery_candle", "",
              f"Seed 1, test set ({gallery['clips']} clips), teacher forced. aux 1 run draws nothing ('missing') on "
              f"{gallery['aux1_missing_total']} of {gallery['events_total']} candle return events; "
              f"{gallery['candidates']} candidates"
              + (f" (also aux 0 = {gallery['require_aux0']})" if gallery["require_aux0"] else "")
              + f", 3 picked with `numpy.random.default_rng({gallery['seed']})`.", "",
              "| event | clip | t | gap | aux 0 outcome | aux 1 outcome |", "|---|---|---|---|---|---|"]
        L += [f"| {i + 1} | {e['clip']} | {e['t']} | {e['gap']} | {e['aux0']} | {e['aux1']} |"
              for i, e in enumerate(gallery["events"])]
    if team is not None:
        L += grid_md(team)
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", help="team results zip (seeds 0 and 2)")
    ap.add_argument("--seed1-runs", required=True)
    ap.add_argument("--seed1-knowledge", required=True)
    ap.add_argument("--team", required=True)
    ap.add_argument("--data", required=True, help="folder with test.npz")
    ap.add_argument("--out", default="results")
    ap.add_argument("--gallery-seed", type=int, default=0)
    ap.add_argument("--gallery-clips", type=int, default=None)
    ap.add_argument("--device", default="cpu", help="cpu, cuda or mps (gallery scoring only)")
    ap.add_argument("--gallery-require-aux0", default="correct",
                    help="also require this aux 0 outcome for picked events ('none' to drop)")
    a = ap.parse_args()

    info = merge(a.zip, a.seed1_runs, a.seed1_knowledge, a.team)
    print(f"merged: {len(info['copied'])} results.json copied, {len(info['kept'])} kept, "
          f"knowledge keys {info['knowledge_keys']}, clashes {len(info['knowledge_clashes'])}")
    for k in info["kept"]:
        print("  kept:", k)
    seeds = seeds_per_setting(a.team)
    print("\nseeds per setting:")
    for k, v in seeds.items():
        print(f"  {k:55s} {v}")

    out = Path(a.out); figs = out / "figures"
    p1, sweep = fig_loss_sweep(a.team, figs)
    p2, knows = fig_knows_vs_draws(a.team, figs)
    s1 = Path(a.seed1_runs)
    req = None if a.gallery_require_aux0.lower() == "none" else a.gallery_require_aux0
    p3, gal = fig_gallery_candle(s1 / "mem1_aux0_train_ret50_s1", s1 / "mem1_aux1_train_ret50_s1",
                                 Path(a.data) / "test.npz", figs, seed=a.gallery_seed,
                                 n_clips=a.gallery_clips, require_aux0=req, device=a.device)
    (out / "loss_tables.md").write_text(tables_md(seeds, info, sweep, knows, gal, a.team))
    print("\nwrote:", *[str(p) for p in (*p1, *p2, *p3, out / "loss_tables.md")], sep="\n  ")


if __name__ == "__main__":
    main()
