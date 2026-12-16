"""
Pixel-level motion evidence (numpy + one OpenCV blur).

Track positions alone cannot prove that a tiny object moves: in a tight row of parked
bikes, association can hop between neighbours and the track "travels" along the row.
So a second, independent test is used: did the pixels inside the detection box change
between now and `gap` frames ago (0.5 s at 10 FPS)?

The comparison is shift-tolerant: the old frame is compared at every offset within
+/- `tol` px and the best match is kept. A hovering drone wobbles by ~1 px, which on a
12 px high-contrast bike would otherwise change many pixels; a moving bike shifts by
tens of pixels in 0.5 s, far beyond the tolerance. Frames are blurred (5x5 Gaussian)
first, because sub-pixel drift makes the sharp edges of 12 px bikes flicker.

Calibrated on our clip (parked row vs moving bikes, every 3rd frame):
  parked bikes: 99th percentile 0 % changed pixels, max 2 %
  moving bikes: 6-24 %  -> threshold 4 %
"""
from collections import deque
import cv2
import numpy as np


class MotionEvidence:
    def __init__(self, gap=5, diff_thresh=30, min_changed=0.04, pad=2, tol=1, blur=5):
        self.gap, self.diff_thresh, self.min_changed, self.pad, self.tol, self.blur = gap, diff_thresh, min_changed, pad, tol, blur
        self.buf = deque(maxlen=gap + 1)

    def push(self, gray):
        """gray: (H, W) uint8 frame. Call once per frame BEFORE the tracker update."""
        if self.blur > 1:
            gray = cv2.GaussianBlur(gray, (self.blur, self.blur), 0)
        self.buf.append(gray.astype(np.int16))

    def changed_fraction(self, box):
        if len(self.buf) <= self.gap:
            return 0.0
        cur, old = self.buf[-1], self.buf[0]
        H, W = cur.shape
        s = self.tol
        x1, y1 = max(s, int(box[0]) - self.pad), max(s, int(box[1]) - self.pad)
        x2, y2 = min(W - s, int(box[2]) + self.pad), min(H - s, int(box[3]) + self.pad)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        patch = cur[y1:y2, x1:x2]
        best = 1.0
        for dy in range(-s, s + 1):
            for dx in range(-s, s + 1):
                d = np.abs(patch - old[y1 + dy:y2 + dy, x1 + dx:x2 + dx])
                best = min(best, float((d > self.diff_thresh).mean()))
        return best

    def __call__(self, box):
        return self.changed_fraction(box) > self.min_changed
