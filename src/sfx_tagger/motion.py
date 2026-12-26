"""Frame-level motion measurements. Coordinates are normalized to the displayed picture."""

import itertools
import math

import cv2 as cv
import numpy as np


def inside(box, point):
    x, y, w, h = box
    return x <= point[0] <= x + w and y <= point[1] <= y + h


def motion(prev, curr, dt):
    h, w = curr.shape
    delta = cv.absdiff(prev, curr)
    if delta.max() < 12:
        return [], None
    pts = cv.goodFeaturesToTrack(prev, 350, 0.006, 5)
    if pts is None:
        return [], None
    nxt, ok, err = cv.calcOpticalFlowPyrLK(
        prev, curr, pts, None, winSize=(21, 21), maxLevel=3
    )
    mask = (ok.ravel() > 0) & (err.ravel() < 24)
    source, target = pts[mask, 0], nxt[mask, 0]
    if len(source) < 2:
        return [], None
    # Subtract only motion supported across the picture, not a single moving foreground.
    camera = None
    shift = target - source
    if len(source) >= 14:
        affine, inliers = cv.estimateAffinePartial2D(
            source, target, ransacReprojThreshold=1.6
        )
        if affine is not None and inliers.mean() > 0.58:
            background = source[inliers.ravel() > 0]
            coverage = cv.contourArea(cv.convexHull(background)) / (w * h)
            if coverage > 0.23:
                expected = cv.transform(source[:, None, :], affine)[:, 0]
                shift = target - expected
                scale = math.hypot(*affine[0, :2])
                angle = math.atan2(affine[1, 0], affine[0, 0])
                center = np.array([w / 2, h / 2])
                displacement = (affine[:, :2] @ center + affine[:, 2] - center) / [w, h]
                camera = {
                    "zoom": float(scale - 1),
                    "rotation": math.degrees(angle),
                    "dx": float(displacement[0]),
                    "dy": float(displacement[1]),
                }
    # Cluster adjacent corners traveling in coherent directions, including opposing objects.
    speed = np.linalg.norm(shift, axis=1)
    moving = np.where((speed > 0.85) & (speed < max(w, h) * 0.44))[0]
    clusters = []
    for i in moving:
        for group in clusters:
            if (
                np.linalg.norm(target[i] - target[group].mean(axis=0))
                > max(w, h) * 0.21
            ):
                continue
            med = np.median(shift[group], axis=0)
            if np.linalg.norm(shift[i] - med) < max(2.0, np.linalg.norm(med) * 0.55):
                group.append(i)
                break
        else:
            clusters.append([i])
    result = []
    for group in clusters:
        if len(group) < 2:
            continue
        points = target[group] / [w, h]
        center = points.mean(axis=0)
        if not inside([0, 0, 1, 1], center):
            continue
        lo = np.clip(points.min(axis=0) - 0.025, 0, 1)
        hi = np.clip(points.max(axis=0) + 0.025, 0, 1)
        v = np.median(shift[group], axis=0) / [w, h]
        result.append(
            {
                "box": [*lo, *(hi - lo)],
                "x": center[0],
                "y": center[1],
                "dx": v[0],
                "dy": v[1],
                "speed": float(np.linalg.norm(v) * 1000 / max(1, dt)),
                "support": len(group),
            }
        )
    return sorted(result, key=lambda m: m["support"], reverse=True)[:12], camera


def track_frames(frames):
    tracks = []
    active = {}
    for frame in frames:
        t = frame["ms"]
        if frame["cut"]:
            active.clear()
        used = set()
        for observation in frame["objects"]:
            best, distance = None, 0.135
            for key, last in active.items():
                if key in used or t - last["ms"] > 120:
                    continue
                dot = last["dx"] * observation["dx"] + last["dy"] * observation["dy"]
                gap = math.hypot(
                    observation["x"] - last["x"] - observation["dx"],
                    observation["y"] - last["y"] - observation["dy"],
                )
                if dot < 0 and gap > 0.04:
                    continue
                if gap < distance:
                    best, distance = key, gap
            if best is None:
                best = len(tracks)
                tracks.append([])
            point = dict(observation, ms=t)
            tracks[best].append(point)
            active[best] = point
            used.add(best)
        active = {i: v for i, v in active.items() if t - v["ms"] <= 120}
    return tracks


def summarize(track):
    peak = max(track, key=lambda m: m["speed"])
    dx = sum(p["dx"] for p in track)
    dy = sum(p["dy"] for p in track)
    travel = sum(math.hypot(p["dx"], p["dy"]) for p in track)
    component = "dx" if abs(dx) > abs(dy) else "dy"
    turns = sum(a[component] * b[component] < 0 for a, b in itertools.pairwise(track))
    direction = (
        ("right" if dx > 0 else "left")
        if abs(dx) > abs(dy)
        else ("down" if dy > 0 else "up")
    )
    start, end = track[0]["ms"], track[-1]["ms"]
    speed = peak["speed"]
    acceleration = (track[-1]["speed"] - track[0]["speed"]) * 1000 / max(1, end - start)
    return {
        "start": start,
        "end": end,
        "ms": peak["ms"],
        "box": peak["box"],
        "direction": direction,
        "travel": round(travel, 4),
        "frames": len(track),
        "support": peak["support"],
        "speed": round(speed, 3),
        "acceleration": round(acceleration, 3),
        "reversals": int(turns),
        "easing": "decelerating" if track[-1]["speed"] < speed * 0.55 else "moving",
    }
