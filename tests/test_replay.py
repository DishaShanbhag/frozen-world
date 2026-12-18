import numpy as np
import pytest

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")

from frozen_world.config import GameConfig
from frozen_world import dataset, evaluate as E, replay as RP

CFG = GameConfig()
CONTEXT = 16


@pytest.fixture(scope="module")
def look():
    return dataset.build_lookaway(5, 7, CFG, gaps=(12, 20))


@pytest.fixture(scope="module")
def rep(look):
    clips = RP.first_clips(look, CFG, "candle", min_t=CONTEXT, by=look["script_gap"])
    cols = [RP.Column(name, E.reference(name, CFG)) for name in ("oracle", "frozen_world", "copy_last")]
    return RP.build(cols, look, CFG, list(clips.values()))


def test_one_clip_per_length_picked_without_looking_at_any_model(look):
    clips = RP.first_clips(look, CFG, "candle", min_t=CONTEXT, by=look["script_gap"])
    assert sorted(clips) == [12, 20]
    scored = set(RP.scored_returns(look, CFG, "candle", min_t=CONTEXT)[0].tolist())
    for g, i in clips.items():
        eligible = [k for k in np.flatnonzero(look["script_gap"] == g) if k in scored]
        assert i == eligible[0]                                # the first clip of that length with a scored return


def test_labels_are_the_scoring_outcomes(rep):
    """Each reference predictor gets the outcome it stands for at every scored return."""
    assert rep.events
    for col, expected in zip(rep.outcomes, ("correct", "frozen", "missing")):
        assert set(col) == set(rep.events)
        assert set(col.values()) == {expected}


def test_gif_frame_delays_are_stored_in_milliseconds(rep, tmp_path):
    out, durations = RP.save_gif(rep, tmp_path / "r.gif", "test", scale=2)
    im = Image.open(out)
    assert im.info["loop"] == 0
    stored = []
    for i in range(im.n_frames):
        im.seek(i)
        stored.append(im.info["duration"])
    T = CFG.clip_len
    events = {t for (_, _, t) in rep.events}
    expected = [RP.HOLD_MS if f in events or f == T - 1 else RP.FRAME_MS for f in range(1, T)]
    assert stored == durations == expected


def test_border_turns_orange_when_the_model_runs_on_its_own(look):
    clips = list(RP.first_clips(look, CFG, "candle", min_t=CONTEXT, by=look["script_gap"]).values())[:1]
    r = RP.build([RP.Column("free", E.reference("oracle", CFG), context=CONTEXT)], look, CFG, clips)
    L = RP._layout(r, 2)
    x = L["m"] + L["col_w"] + L["gap"]                           # first model tile
    y = L["head"] + L["cap"] + CFG.height * 2 + 10 + 46
    for f, colour in ((CONTEXT, RP.REAL_INPUT), (CONTEXT + 1, RP.OWN_INPUT)):
        assert RP.frame_image(r, f, "t", scale=2).getpixel((x, y)) == colour


def test_faint_drawings_survive_the_gif_palette():
    levels = np.array([0.0, 0.2, 0.4, 0.6, 1.0])
    img = Image.fromarray((np.stack([levels] * 3, -1)[None] * 255).round().astype(np.uint8))
    q = np.asarray(img.quantize(palette=RP._palette(), dither=Image.Dither.NONE).convert("RGB"))[0, :, 0]
    assert list(q) == [0, 51, 102, 153, 255]


def _tile_at(img, x, y, L):
    """Pixels inside the border of the tile whose border starts at (x, y)."""
    b, w, h = L["b"], L["tw"], L["th"]
    return np.asarray(img)[y + b:y + b + h, x + b:x + b + w]


def test_every_tile_shows_the_frame_it_claims(rep):
    """The oracle column predicts the true frames, so its tile must equal the real tile at every frame."""
    L = RP._layout(rep, 2)
    for f in (1, 17, CFG.clip_len - 1):
        img = RP.frame_image(rep, f, "t", scale=2)
        for r in range(len(rep.clips)):
            y = L["head"] + r * L["row_h"] + L["cap"] + CFG.height * 2 + 10 + 46
            real = _tile_at(img, L["m"], y, L)
            oracle = _tile_at(img, L["m"] + L["col_w"] + L["gap"], y, L)
            assert real.any() and (real == oracle).all()
            cam = int(rep.states["cam_x"][r, f])                  # the world strip shows the same view
            assert np.array_equal(rep.world[r, f][..., cam:cam + CFG.view_w], rep.real[r, f])


def test_free_running_columns_only_score_returns_after_their_context(rep, look):
    times = sorted({t for (_, _, t) in rep.events})
    assert len(times) > 1
    ctx = times[-1]
    r = RP.build([RP.Column("free", E.reference("oracle", CFG), context=ctx)], look, CFG, rep.clips)
    assert set(r.outcomes[0]) == {e for e in r.events if e[2] >= ctx}
    early = [e for e in r.events if e[2] < ctx][0]
    assert RP._outcomes_so_far(r, 0, early[1], early[2])[early[0]] == "not scored"


def test_outcomes_follow_their_row(look, rep):
    """A predictor that is right on row 0 and repeats the last frame on row 1."""
    def mixed(sb, device):
        out = E.reference("oracle", CFG)(sb, device)
        out[1:] = E.reference("copy_last", CFG)(sb, device)[1:]
        return out
    r = RP.build([RP.Column("mixed", mixed)], look, CFG, rep.clips)
    T = CFG.clip_len
    for row, expected in ((0, "correct"), (1, "missing")):
        assert {o for (_, rr, _), o in r.outcomes[0].items() if rr == row} == {expected}
        assert set(RP._outcomes_so_far(r, 0, row, T - 1).values()) == {expected}


def test_still_shows_every_column_at_its_key_frames(rep, tmp_path):
    out = RP.save_still(rep, tmp_path / "s.png", "test", row=0)
    picks, t = RP.key_frames(rep, 0)
    S = RP._still_layout(rep, len(picks))
    img = Image.open(out)
    assert img.size == (S["width"], S["height"]) and any(f == t for f, _ in picks)
    L = dict(b=S["b"], tw=S["tw"], th=S["th"])
    for k, (f, _) in enumerate(picks):
        real = _tile_at(img, S["x"](k), S["y"](0), L)
        assert real.any()
        for j in range(1, 1 + len(rep.columns)):                 # oracle row equals the real row
            tile = _tile_at(img, S["x"](k), S["y"](j), L)
            assert tile.any()
            if j == 1:
                assert (tile == real).all()


def test_key_frame_labels_match_what_is_on_screen():
    """Including returns of an object last seen at frame 0, which has no prediction to show."""
    from frozen_world import game
    s = dataset.build_split(400, 0.5, 11, CFG)
    c, t, g = RP.scored_returns(s, CFG, "candle")
    picks = [(int(ci), int(ti)) for ci, ti, gi in zip(c, t, g) if ti == gi][:2]       # last seen at frame 0
    picks += [(int(ci), int(ti)) for ci, ti, gi in zip(c, t, g) if ti > gi][:2]
    assert len(picks) == 4
    r = RP.build([RP.Column("oracle", E.reference("oracle", CFG))], s, CFG, [p[0] for p in picks])
    hid = game.visibility(r.states, CFG)["candle_hid"]
    for row, (_, t_ev) in enumerate(picks):
        frames, t_back = RP.key_frames(r, row, min_t=t_ev)
        assert t_back == t_ev and all(f >= 1 for f, _ in frames)
        for f, label in frames:
            hidden = bool(hid[row, f])
            if label == "last seen":
                assert not hidden
            elif label in ("out of view", "just before"):
                assert hidden
            elif label == "back in view":
                assert not hidden and f == t_ev


def test_dark_theme_changes_only_the_page(look):
    clips = list(RP.first_clips(look, CFG, "candle", min_t=CONTEXT, by=look["script_gap"]).values())[:1]
    r = RP.build([RP.Column("free", E.reference("oracle", CFG), context=CONTEXT)], look, CFG, clips)
    L = RP._layout(r, 2)
    x = L["m"] + L["col_w"] + L["gap"]
    y = L["head"] + L["cap"] + CFG.height * 2 + 10 + 46
    light, dark = (RP.frame_image(r, CONTEXT + 1, "t", scale=2, theme=t) for t in ("light", "dark"))
    assert light.getpixel((2, 2)) == RP.THEMES["light"]["bg"] and dark.getpixel((2, 2)) == RP.THEMES["dark"]["bg"]
    assert light.getpixel((x, y)) == dark.getpixel((x, y)) == RP.OWN_INPUT
    tile = lambda img: _tile_at(img, x, y, L)
    assert (tile(light) == tile(dark)).all()                    # the game frame itself is unchanged
    page = [c for t in RP.THEMES.values() for c in t.values() if c is not None]
    img = Image.new("RGB", (len(page), 1)); img.putdata(page)
    q = img.quantize(palette=RP._palette(), dither=Image.Dither.NONE).convert("RGB")
    assert [tuple(c) for c in np.asarray(q)[0].tolist()] == page   # every theme colour survives the GIF palette
