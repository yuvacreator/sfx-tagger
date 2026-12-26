"""Identify short UI sequences without treating every repeated motion as a button."""


def mark_groups(cues):
    run = []

    def finish():
        if len(run) >= 2:
            for c in run:
                c["ui_sequence"] = run[0]["event_id"]

    last_key = None
    for c in cues:
        explicit = c["group"] != c["element_id"]
        key = (
            c["group"] if explicit else None,
            c["object_type"],
            c["material"],
            c["phase"],
            c["type"],
        )
        eligible = c["type"] in ("pip_in", "pip_move") and (
            explicit
            or c["object_type"]
            in {"panel", "icon", "button", "chart", "paper", "passport"}
        )
        if (
            not eligible
            or key != last_key
            or (run and c["time_ms"] - run[-1]["time_ms"] > 700)
        ):
            finish()
            run = []
        if eligible:
            run.append(c)
        last_key = key
    finish()


def row_tracks(v):
    """Look for three or more short tracks advancing down or up the frame."""
    runs = []
    run = []
    for t in sorted(v["tracks"], key=lambda t: t["ms"]):
        x, y, w, h = t["box"]
        if not (
            t["support"] >= 2
            and t["frames"] >= 4
            and t["travel"] >= 0.055
            and w >= 0.09
            and 0.02 <= h <= 0.17
            and w > h * 1.5
        ):
            continue
        if run:
            prev = run[-1]
            dt = t["ms"] - prev["ms"]
            if dt < 125:
                continue
            dy = y - prev["box"][1]
            if (
                dt > 680
                or not 0.017 <= abs(dy) <= 0.17
                or any(prev["ms"] <= c <= t["ms"] for c in v["cuts"])
                or (len(run) > 1 and dy * (prev["box"][1] - run[-2]["box"][1]) <= 0)
            ):
                runs.append(run)
                run = []
        run.append(t)
    runs.append(run)
    groups = {}
    for seq in runs:
        if len(seq) < 3 or sum(t["support"] >= 3 for t in seq) < 2:
            continue
        for t in seq:
            groups[id(t)] = f"rows_{seq[0]['ms']}"
    return groups
