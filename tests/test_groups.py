from pathlib import Path

import numpy as np

from sfx_tagger import critic, planner
from sfx_tagger.director import propose


def item(name, category="ui_pop"):
    return dict(
        path=name,
        filename=name,
        audio_id=name,
        category=category,
        duration_sec=0.15,
        peak_db=-3,
        active_start_ms=0,
        active_end_ms=150,
        active_peak_offset_ms=25,
        onset_ms=0,
    )


def plan(monkeypatch, items, cues):
    monkeypatch.setattr(planner, "probe_video_duration", lambda _: 30)
    return planner.build_layered_plan(
        Path("missing.mp4"), dict(items=items), cues=cues, style="tech-promo"
    )


def groups():
    return [
        dict(type="pip_in", object_type="panel", time_ms=t)
        for t in [2700, 2990, 3280, 22840, 23330, 23820, 24310]
    ]


def test_reel_ui_groups(monkeypatch):
    p = plan(
        monkeypatch,
        [item("click1"), item("click2"), item("whoosh", "whoosh")],
        groups(),
    )
    assert [l["role"] for l in p["layers"]] == ["tap"] * 7
    names = [l["filename"] for l in p["layers"]]
    assert len(set(names[:3])) == len(set(names[3:])) == 1
    assert names[0] != names[-1]


def test_single_library_and_camera(monkeypatch):
    p = plan(
        monkeypatch,
        [item("click"), item("whoosh", "whoosh")],
        groups() + [dict(type="zoom", time_ms=5000, layers=1)],
    )
    assert sum(l["role"] == "tap" for l in p["layers"]) == 7
    assert [l["role"] for l in p["layers"] if l["event"] == "zoom"] == ["motion"]


def test_repeated_rows_detected():
    v = dict(
        fps=60,
        cuts=[],
        scenes=[],
        cameras=[],
        tracks=[
            dict(
                ms=800 + i * 310,
                start=720 + i * 310,
                end=1000 + i * 310,
                travel=0.16,
                frames=10,
                speed=1,
                support=2 if i == 2 else 6,
                box=[0.15, 0.2 + i * 0.09, 0.32, 0.07],
                direction="right",
                reversals=0,
            )
            for i in range(4)
        ],
    )
    cues, _ = propose(v, dict(segments=[], transients=[]))
    assert [c["time_ms"] for c in cues] == [800, 1110, 1420, 1730]
    assert len({c["group"] for c in cues}) == 1


def test_slide_vs_whoosh(monkeypatch):
    p = plan(
        monkeypatch,
        [item("air slide", "whoosh"), item("clean whoosh", "whoosh")],
        [dict(type="zoom", time_ms=1000, layers=1)],
    )
    assert p["layers"][0]["filename"] == "clean whoosh"


def test_group_score_and_benchmark(monkeypatch):
    from sfx_tagger.benchmark import evaluate

    p = plan(monkeypatch, [item("click1"), item("click2")], groups())
    assert len({l["fit_score"] for l in p["layers"]}) == 1
    scores = evaluate(p, groups(), 1)
    assert scores["repeat_uses"] == scores["group_reuses"] == 5
    assert scores["other_reuses"] == 0 and scores["precision"] == scores["recall"] == 1


def test_group_without_ui_keeps_motion(monkeypatch):
    p = plan(monkeypatch, [item("whoosh", "whoosh")], groups())
    assert len(p["layers"]) == 7 and all(l["role"] == "motion" for l in p["layers"])


def test_level_correction(monkeypatch):
    def volume(v):
        monkeypatch.setattr(critic, "decode", lambda *_: np.full(3000, v))
        t = dict(path="x", trim_start_ms=0, trim_end_ms=200, gain_db=-12, volume=0.25)
        critic.balance_motion(t)
        return t["gain_db"]

    assert -16 <= volume(0.9) < -12 < volume(0.1) <= -9.5


def test_explicit_group_and_break(monkeypatch):
    cues = [
        dict(type="pip_move", group="docs", time_ms=t) for t in (500, 800, 2200, 2500)
    ]
    p = plan(monkeypatch, [item("click1"), item("click2")], cues)
    a, b, c, d = [l["filename"] for l in p["layers"]]
    assert a == b and c == d and b != c


def test_group_threshold(monkeypatch):
    monkeypatch.setattr(planner, "probe_video_duration", lambda _: 30)
    p = planner.build_layered_plan(
        Path("missing.mp4"),
        dict(items=[item("click")]),
        cues=groups(),
        max_fit_score=-999,
    )
    assert p["layers"] == []


def test_air_does_not_add_slide(monkeypatch):
    p = plan(
        monkeypatch,
        [
            item("air slide", "whoosh"),
            item("clean whoosh", "whoosh"),
            item("fast swish", "whoosh"),
        ],
        [dict(type="pip_move", time_ms=1000, layers=2)],
    )
    assert len(p["layers"]) == 2 and all(
        "slide" not in l["filename"] for l in p["layers"]
    )


def test_group_simultaneous_one_attack(monkeypatch):
    p = plan(
        monkeypatch,
        [item("click")],
        [dict(type="pip_in", object_type="panel", time_ms=800)] * 3,
    )
    assert len(p["layers"]) == 1
    assert sum(bool(r["chosen_layers"]) for r in p["coverage"]) == 1
