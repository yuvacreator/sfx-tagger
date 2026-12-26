"""Score planned contacts against editor annotations, once per contact."""

from collections import Counter


def evaluate(plan, truth, tolerance):
    if tolerance < 0:
        raise ValueError("Tolerance must be nonnegative")
    layers = plan["layers"]
    played = {l["event_id"] for l in layers}
    proposed = sorted(c["time_ms"] for c in plan["cues"] if c["event_id"] in played)
    expected = sorted(x["time_ms"] for x in truth)
    i = 0
    hits = 0
    for ms in expected:
        while i < len(proposed) and proposed[i] < ms - tolerance:
            i += 1
        if i < len(proposed) and proposed[i] <= ms + tolerance:
            hits += 1
            i += 1
    counts = Counter(l.get("audio_id") or l["path"] for l in layers)
    groups = Counter(
        (l["ui_sequence"], l.get("audio_id") or l["path"])
        for l in layers
        if l.get("ui_sequence")
    )
    intentional = sum(n - 1 for n in groups.values())
    return {
        "matched": hits,
        "missed": len(expected) - hits,
        "extra": len(proposed) - hits,
        "precision": hits / len(proposed) if proposed else None,
        "recall": hits / len(expected) if expected else None,
        "repeat_uses": len(layers) - len(counts),
        "group_reuses": intentional,
        "other_reuses": len(layers) - len(counts) - intentional,
        "tolerance_ms": tolerance,
    }
