"""
End-to-end pipeline: video -> tiled YOLO detection -> custom tracker -> annotated video + stats.
Usage: python run.py --video data/input_720p10.mp4 --out_dir outputs
"""
import argparse, json, os, platform, subprocess, time
from collections import deque
import cv2
import numpy as np
import torch
from detector import TiledDetector
from tracker import SmallVehicleTracker, TrackerConfig
from motion import MotionEvidence

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--out_dir", default="outputs")
ap.add_argument("--weights", default="yolo11s.pt", help="yolo11s.pt (COCO) or hf:<repo>/<file>, e.g. hf:mshamrai/yolov8s-visdrone/best.pt")
ap.add_argument("--no_tiles", action="store_true", help="ablation: full-frame detection only")
ap.add_argument("--lag", type=int, default=10, help="render delay in frames (lets the 'moving' decision be made before drawing)")
ap.add_argument("--hide_static", action="store_true", help="do not draw ignored stationary tracks in grey")
ap.add_argument("--max_frames", type=int, default=None)
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

cap = cv2.VideoCapture(a.video)
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if (W, H) != (1280, 720) or abs(fps - 10) > 0.5:
    print(f"WARNING: input is {W}x{H} @ {fps:.1f} FPS; expected 1280x720 @ 10 FPS (run prepare_video.py)")

det = TiledDetector(a.weights, use_tiles=not a.no_tiles)
cfg = TrackerConfig()
trk = SmallVehicleTracker((W, H), cfg)
motion = MotionEvidence()

raw_path = os.path.join(a.out_dir, "_raw.mp4")
writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps or 10, (W, H))
mot = open(os.path.join(a.out_dir, "tracks_mot.txt"), "w")
next_display_id = [1]
all_tracks = {}
det_sizes = []


def color(i):
    rng = np.random.default_rng(i * 7919)
    return tuple(int(v) for v in rng.integers(60, 255, 3))


def render(frame_idx, img, records):
    for t, box, conf in records:
        x1, y1, x2, y2 = map(int, box)
        if t.display:
            if t.display_id is None:
                t.display_id = next_display_id[0]
                next_display_id[0] += 1
            c = color(t.display_id)
            t.trail.append(((x1 + x2) // 2, (y1 + y2) // 2))
            t.trail = t.trail[-8:]
            for p, q in zip(t.trail[:-1], t.trail[1:]):
                cv2.line(img, p, q, c, 2)
            cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
            label = f"{t.display_id} {det.names[t.cls][:4]}"
            cv2.putText(img, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(img, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)
            mot.write(f"{frame_idx},{t.display_id},{x1},{y1},{x2 - x1},{y2 - y1},{conf:.3f},-1,-1,-1\n")
        elif t.confirmed_ever and not a.hide_static:
            cv2.rectangle(img, (x1, y1), (x2, y2), (150, 150, 150), 1)
            cv2.putText(img, "static", (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
    cv2.putText(img, f"frame {frame_idx}  moving two-wheelers: {sum(1 for r in records if r[0].display)}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    writer.write(img)


buffer = deque()
t_det = t_trk = 0.0
frame_idx = 0
t_start = time.perf_counter()
while True:
    ok, img = cap.read()
    if not ok or (a.max_frames and frame_idx >= a.max_frames):
        break
    frame_idx += 1

    t0 = time.perf_counter()
    dets = det(img)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    motion.push(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    matched = trk.update(dets, motion)
    t2 = time.perf_counter()
    t_det += t1 - t0
    t_trk += t2 - t1

    for d in dets:
        if d["conf"] >= cfg.high_conf:
            x1, y1, x2, y2 = d["box"]
            det_sizes.append(max(x2 - x1, y2 - y1))
    for t in trk.tracks:
        all_tracks[id(t)] = t
    # record now, draw `lag` frames later, once we know whether each track is a moving vehicle
    buffer.append((frame_idx, img, [(t, t.box, t.conf) for t in matched]))
    if len(buffer) > a.lag:
        render(*buffer.popleft())
    if frame_idx % 50 == 0:
        print(f"frame {frame_idx}: {len(dets)} dets, {len(trk.tracks)} live tracks")
while buffer:
    render(*buffer.popleft())
t_total = time.perf_counter() - t_start
writer.release(); mot.close()

# browser-friendly H.264 copy
out_video = os.path.join(a.out_dir, "annotated.mp4")
try:
    subprocess.run(["ffmpeg", "-y", "-i", raw_path, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out_video],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(raw_path)
except Exception:
    out_video = raw_path

# ---- stats ----
reported = [t for t in all_tracks.values() if t.display_id is not None]
static = [t for t in all_tracks.values() if t.confirmed_ever and not t.moving]
lengths = np.array([t.hits for t in reported]) / (fps or 10)
speeds = np.array([np.linalg.norm(t.kf.x[2:]) for t in reported])
sizes = np.array(det_sizes)
hw = torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"CPU: {platform.processor() or platform.machine()} ({os.cpu_count()} threads)"
stats = {
    "frames": frame_idx,
    "hardware": hw,
    "tiling": not a.no_tiles,
    "weights": a.weights,
    "throughput_fps_detect_plus_track": round(frame_idx / (t_det + t_trk), 2),
    "throughput_fps_end_to_end": round(frame_idx / t_total, 2),
    "ms_per_frame_detector": round(1000 * t_det / frame_idx, 1),
    "ms_per_frame_tracker": round(1000 * t_trk / frame_idx, 2),
    "confident_detections": int(len(sizes)),
    "pct_detections_under_40px": round(100 * float((sizes < 40).mean()), 1) if len(sizes) else None,
    "median_detection_size_px": round(float(np.median(sizes)), 1) if len(sizes) else None,
    "moving_tracks_reported": len(reported),
    "stationary_tracks_ignored": len(static),
    "median_track_duration_s": round(float(np.median(lengths)), 2) if len(lengths) else None,
    "short_tracks_under_1s": int((lengths < 1.0).sum()),
    "track_speed_px_per_frame_median": round(float(np.median(speeds)), 1) if len(speeds) else None,
    "track_speed_px_per_frame_p95": round(float(np.percentile(speeds, 95)), 1) if len(speeds) else None,
}
with open(os.path.join(a.out_dir, "stats.json"), "w") as f:
    json.dump(stats, f, indent=2)
print(json.dumps(stats, indent=2))
print("Saved", out_video)
