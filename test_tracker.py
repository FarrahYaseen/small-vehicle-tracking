"""Synthetic sanity test for the tracker (no video needed): python test_tracker.py"""
import numpy as np
from tracker import SmallVehicleTracker
from motion import MotionEvidence

rng = np.random.default_rng(0)
def box(cx, cy, s=12):
    return [cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2]

# A: bike left->right, 20 px/frame (> its own 12 px size, so IoU between frames is 0)
# B: bike right->left on a crossing path with A, with a 3-frame occlusion
# P: parked bike that never moves (must never be reported)
truth = {}
tr = SmallVehicleTracker((1280, 720))
mot = MotionEvidence()
for f in range(60):
    dets = []
    ax, ay = 40 + 20 * f, 300 + 2 * f
    bx, by = 1240 - 18 * f, 380 - 2 * f
    if 0 <= ax <= 1280: dets.append(("A", ax, ay))
    if 0 <= bx <= 1280 and not (18 <= f <= 20): dets.append(("B", bx, by))
    # parked row: 6 bikes 14 px apart (neighbour-hopping must not look like motion)
    for k in range(6):
        if rng.random() > 0.3: dets.append((f"P{k}", 560 + 14 * k, 600))
    # synthetic image: every object is drawn (even when its detection is dropped)
    img = np.full((720, 1280), 60, np.uint8)
    objs = [(g, x, y) for g, x, y in dets] + [(f"P{k}", 560 + 14 * k, 600) for k in range(6)]
    for g, x, y in objs:
        img[int(y) - 6:int(y) + 6, int(x) - 6:int(x) + 6] = 200
    mot.push(img)
    input_ = [{"box": box(x + rng.normal(0, 1), y + rng.normal(0, 1)),
               "conf": float(rng.uniform(0.15, 0.9)), "cls": 3, "gt": g} for g, x, y in dets]
    for t in tr.update(input_, mot):
        # find which gt this track matched this frame (closest det)
        c = t.kf.x[:2]
        g = min(input_, key=lambda d: np.hypot((d["box"][0] + d["box"][2]) / 2 - c[0], (d["box"][1] + d["box"][3]) / 2 - c[1]))["gt"]
        truth.setdefault(id(t), {"gts": set(), "track": t})["gts"].add(g)

reported = [v for v in truth.values() if v["track"].display]
print("reported tracks:", len(reported))
for v in reported:
    print("  gts covered:", v["gts"], "hits:", v["track"].hits)
assert all(len(v["gts"]) == 1 for v in reported), "ID switch detected"
assert not any(g.startswith("P") for v in reported for g in v["gts"]), "parked bike was reported"
assert {g for v in reported for g in v["gts"]} == {"A", "B"}, "missed a moving bike"
print("OK: 2 moving bikes tracked with stable IDs through crossing + occlusion, parked bike ignored")
