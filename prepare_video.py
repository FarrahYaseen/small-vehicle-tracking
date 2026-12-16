"""
Convert any source video to the required format: 1280x720, 10 FPS, no audio.
Usage: python prepare_video.py --src raw.mp4 --out data/input_720p10.mp4 [--start 0 --duration 60]
       [--crop 1080:608:0:1000]   # w:h:x:y crop BEFORE resizing, e.g. to take a 16:9 strip from a portrait video
"""
import argparse, subprocess, cv2

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", default="data/input_720p10.mp4")
ap.add_argument("--start", type=float, default=0)
ap.add_argument("--duration", type=float, default=None)
ap.add_argument("--crop", default=None, help="w:h:x:y region of the source to keep (ffmpeg crop)")
a = ap.parse_args()

import os; os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
vf = ("crop=" + a.crop + "," if a.crop else "") + "fps=10,scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2"
cmd = ["ffmpeg", "-y", "-ss", str(a.start), "-i", a.src]
if a.duration:
    cmd += ["-t", str(a.duration)]
cmd += ["-vf", vf, "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", a.out]
subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

cap = cv2.VideoCapture(a.out)
w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Saved {a.out}: {w}x{h} @ {fps:.1f} FPS, {n} frames = {n / fps:.1f} s")
if n / fps < 30:
    print("WARNING: shorter than the required 30 seconds")
