from functools import lru_cache
import numpy as np
import pytest

from sfx_tagger import critic
from sfx_tagger.benchmark import evaluate
from sfx_tagger.director import beats, propose


def scene():
    track = dict(
        ms=510,
        frames=8,
        travel=0.3,
        support=24,
        speed=1,
        reversals=0,
        direction="left",
        box=[0.1, 0.1, 0.1, 0.1],
    )
    return dict(fps=30, tracks=[track], cuts=[1400], cameras=[], scenes=[]), dict(
        segments=[], transients=[]
    )


def test_title_and_motion():
    v, a = scene()
    v["scenes"] = [
        dict(ms=1500, text=[dict(value="Glass", confidence=0.95, box=[0, 0, 0.4, 0.3])])
    ]
    c, _ = propose(v, a)
    assert c[0]["direction"] == "left"
    assert c[1]["type"] == "reveal" and c[1]["material"] == "glass"


def test_dialogue_face():
    v, a = scene()
    v["scenes"] = [dict(ms=530, faces=[[0, 0, 0.5, 0.5]])]
    a["segments"] = [dict(start_ms=0, end_ms=1600)]
    c, s = propose(v, a)
    assert len(c) == len(s) == 1 and c[0]["layers"] == 1


def test_existing_attack():
    v, a = scene()
    a["transients"] = [500, 1400]
    assert not propose(v, a)[0]


def test_beat_snap():
    v, a = scene()
    a["transients"] = [0, 500, 1000]
    assert beats(a["transients"]) == [500]
    assert propose(v, a)[0][0]["time_ms"] == 500


def test_cluster():
    v, a = scene()
    v["tracks"] *= 3
    assert len(propose(v, a)[1]) == 2


def test_no_motion():
    v, a = scene()
    v.update(tracks=[], cuts=[])
    assert propose(v, a) == ([], [])


def test_cancellation():
    x = np.ones(160) * 0.2
    assert critic.collision(("a", 0, x, x), ("b", 0, -x, x)) >= 2
    assert critic.collision(("a", 0, x, x), ("b", 160, -x, x)) == 0


def test_reuse(monkeypatch):
    monkeypatch.setattr(critic, "decode", lru_cache()(lambda *_: np.ones(160) * 0.1))

    def layer(i):
        alts = [
            dict(
                path=p,
                start_ms=i * 500,
                trim_start_ms=0,
                trim_end_ms=10,
                volume=0.1,
                category="cut",
                element_id=str(i),
                fit_score=0.1 * k,
            )
            for k, p in enumerate("ab")
        ]
        return dict(
            **alts[0],
            role="action",
            event="cut",
            layer_id=str(i),
            event_id=str(i),
            beat_ms=i * 500,
            alternatives=alts,
            selected_take=1,
            locked=False,
        )

    plan = dict(layers=[layer(1), layer(2)], coverage=[])
    critic.optimize(plan, scene()[1], dict(mode="manual", device="full"), [])
    assert len({x["path"] for x in plan["layers"]}) == 2


def test_one_to_one():
    p = dict(
        cues=[dict(event_id="a", time_ms=100)],
        layers=[dict(event_id="a", path="a")] * 2,
    )
    r = evaluate(p, [dict(time_ms=90), dict(time_ms=110)], 20)
    assert r["matched"] == r["missed"] == r["repeat_uses"] == 1


def test_opencv_tracking():
    pytest.importorskip("cv2")
    from sfx_tagger.motion import motion

    frame = np.zeros((128, 128), np.uint8)
    assert motion(frame, frame, 33) == ([], None)
