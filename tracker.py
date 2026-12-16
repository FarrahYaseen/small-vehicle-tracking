"""
Hand-written multi-object tracker for small, fast two-wheelers at low framerate (10 FPS).

Why not IoU matching: a 25 px motorbike moving 30 px/frame has IoU = 0 with its own
previous box, so association is done on predicted CENTRE position with a Kalman filter,
scored by Gaussian negative log-likelihood (Mahalanobis distance + log-det of the
innovation covariance), plus size and class terms. Hungarian assignment (scipy).

Lifecycle: tentative -> confirmed (min_hits) -> lost (coasting, max_age) -> deleted.
Only tracks that are confirmed AND have actually moved are reported ("moved" = displaced
by 2 body lengths within 2 s AND pixel-level motion evidence, see motion.py).
Only numpy + scipy are used.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment

INF = 1e9


@dataclass
class TrackerConfig:
    # detections
    high_conf: float = 0.35         # stage-1 detections; only these can start tracks
    low_conf: float = 0.10          # stage-2 detections; can only extend existing tracks
    # motion model (units: pixels, frames)
    init_vel_std: float = 12.0      # unknown velocity at birth (px/frame); ~ measured median speed 11.5
    accel_std: float = 4.0          # process noise: how much velocity can change per frame
    meas_std_frac: float = 0.10     # centre measurement noise as a fraction of box size
    min_meas_std: float = 2.0       # ...but never below 2 px (small boxes jitter by pixels)
    gate_chi2: float = 9.21         # chi-square 99% gate, 2 DOF
    max_speed: float = 25.0         # px/frame physical cap. Scene scale ~10 px/m (lane ~35 px), so
                                    # 25 px/frame at 10 FPS = 25 m/s = 90 km/h. A track may only claim a
                                    # detection within max_speed * frames-since-last-hit (+ one box size)
                                    # of where it was last SEEN; stops coasting tracks jumping bikes.
    size_weight: float = 2.0        # cost per unit of |log size ratio|
    class_penalty: float = 1.0      # bicycle <-> motorcycle confusion is common: soft, not hard
    # lifecycle
    min_hits: int = 3               # hits needed to confirm (0.3 s at 10 FPS)
    tentative_max_miss: int = 1     # tentative tracks die after this many consecutive misses
    max_age: int = 15               # confirmed tracks coast up to 1.5 s through occlusion
    exit_margin: int = 10           # px; a lost track predicted outside the frame is deleted at once
    # "moving" definition
    move_min_px: float = 30.0       # displacement must exceed max(move_min_px, move_frac * box diagonal)
    move_frac: float = 2.0         # 2 body lengths: hopping between neighbours in a parked row stays below this
    min_motion_votes: int = 3       # ...AND pixel motion evidence (motion.py) in >= 3 matched frames of that window
    move_window: int = 20           # ...within the last 20 frames (2 s). A window (not "since birth")
                                    # makes slow camera drift (~18 px over 36 s on our clip) harmless.


class KalmanCV:
    """Constant-velocity Kalman filter on the box centre. State = [cx, cy, vx, vy]."""
    F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    G = np.array([[0.5, 0], [0, 0.5], [1, 0], [0, 1]], float)   # white-noise acceleration

    def __init__(self, cx, cy, size, cfg):
        self.cfg = cfg
        self.x = np.array([cx, cy, 0.0, 0.0])
        r = self.meas_std(size)
        self.P = np.diag([r ** 2, r ** 2, cfg.init_vel_std ** 2, cfg.init_vel_std ** 2])
        self.Q = self.G @ self.G.T * cfg.accel_std ** 2

    def meas_std(self, size):
        return max(self.cfg.min_meas_std, self.cfg.meas_std_frac * size)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def _innov(self, z, size):
        S = self.H @ self.P @ self.H.T + np.eye(2) * self.meas_std(size) ** 2
        return z - self.H @ self.x, S

    def nll_terms(self, z, size):
        """Returns (squared Mahalanobis distance, log det S)."""
        y, S = self._innov(z, size)
        return float(y @ np.linalg.solve(S, y)), float(np.log(np.linalg.det(S)))

    def update(self, z, size):
        y, S = self._innov(z, size)
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P


class Track:
    def __init__(self, det, frame, cfg):
        x1, y1, x2, y2 = det["box"]
        cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        self.cfg = cfg
        self.kf = KalmanCV(cx, cy, max(w, h), cfg)
        self.w, self.h = w, h
        self.cls_votes = {det["cls"]: det["conf"]}
        self.conf = det["conf"]
        self.hits, self.misses = 1, 0
        self.state = "tentative"
        self.confirmed_ever = False
        self.start = np.array([cx, cy])
        self.pos_hist = [(frame, np.array([cx, cy]), False)]
        self.moving = False
        self.display_id = None          # assigned only when first drawn -> IDs are 1..N without gaps
        self.last_frame = frame
        self.last_pos = np.array([cx, cy])
        self.now = frame
        self.trail = []

    @property
    def cls(self):
        return max(self.cls_votes, key=self.cls_votes.get)   # confidence-weighted class vote

    @property
    def box(self):
        cx, cy = self.kf.x[:2]
        return np.array([cx - self.w / 2, cy - self.h / 2, cx + self.w / 2, cy + self.h / 2])

    @property
    def display(self):
        return self.confirmed_ever and self.moving

    def update(self, det, frame, motion=None):
        x1, y1, x2, y2 = det["box"]
        evidence = motion is not None and motion(det["box"])
        w, h = x2 - x1, y2 - y1
        self.kf.update(np.array([(x1 + x2) / 2, (y1 + y2) / 2]), max(w, h))
        v = self.kf.x[2:]
        sp = np.linalg.norm(v)
        if sp > self.cfg.max_speed:                      # clamp implausible velocity estimates
            self.kf.x[2:] = v * self.cfg.max_speed / sp
        self.last_pos = self.kf.x[:2].copy()
        self.w, self.h = 0.5 * self.w + 0.5 * w, 0.5 * self.h + 0.5 * h   # smooth noisy small boxes
        self.cls_votes[det["cls"]] = self.cls_votes.get(det["cls"], 0) + det["conf"]
        self.conf = det["conf"]
        self.hits += 1
        self.misses = 0
        self.last_frame = frame
        if self.state != "confirmed" and self.hits >= self.cfg.min_hits:
            self.state, self.confirmed_ever = "confirmed", True
        elif self.state == "lost":
            self.state = "confirmed"
        # moving = filtered centre has travelled further than its own size (sticky once true,
        # so a bike that stops at a light keeps its ID)
        pos = self.kf.x[:2].copy()
        self.pos_hist.append((frame, pos, evidence))
        self.pos_hist = [h for h in self.pos_hist if frame - h[0] <= self.cfg.move_window]
        if not self.moving:
            diag = np.hypot(self.w, self.h)
            ref = self.pos_hist[0][1]                    # oldest position inside the window
            displaced = np.linalg.norm(pos - ref) > max(self.cfg.move_min_px, self.cfg.move_frac * diag)
            pixels_changed = motion is None or sum(h[2] for h in self.pos_hist) >= self.cfg.min_motion_votes
            if displaced and pixels_changed:
                self.moving = True


class SmallVehicleTracker:
    def __init__(self, frame_size, cfg=None):
        self.cfg = cfg or TrackerConfig()
        self.W, self.H = frame_size
        self.tracks = []
        self.frame = 0

    def _cost_matrix(self, tracks, dets):
        """Vectorised (T x D) cost: Gaussian NLL of the detection centre under each track's
        Kalman prediction (Mahalanobis^2 + log det S) + size term + soft class term.
        INF where the chi-square gate or the physical speed gate rejects the pair."""
        cfg = self.cfg
        B = np.array([d["box"] for d in dets], float)                       # (D, 4)
        Z = np.stack([(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2], 1)  # (D, 2)
        wd, hd = B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]
        sd = np.maximum(wd, hd)
        dcls = np.array([d["cls"] for d in dets])
        X = np.array([t.kf.x[:2] for t in tracks])                           # (T, 2)
        P = np.array([t.kf.P[:2, :2] for t in tracks])                       # (T, 2, 2)
        last = np.array([t.last_pos for t in tracks])
        dt = np.array([max(1, t.now - t.last_frame) for t in tracks], float)
        tw, th = np.array([t.w for t in tracks]), np.array([t.h for t in tracks])
        tcls = np.array([t.cls for t in tracks])

        r2 = np.maximum(cfg.min_meas_std, cfg.meas_std_frac * sd) ** 2        # (D,)
        a = P[:, None, 0, 0] + r2[None]                                       # S = [[a, b], [b, c]]
        b = np.broadcast_to(P[:, None, 0, 1], a.shape)
        c = P[:, None, 1, 1] + r2[None]
        det = a * c - b * b
        y = Z[None] - X[:, None]                                              # (T, D, 2)
        d2 = (c * y[..., 0] ** 2 - 2 * b * y[..., 0] * y[..., 1] + a * y[..., 1] ** 2) / det
        cost = d2 + np.log(det)
        cost += cfg.size_weight * (np.abs(np.log(wd[None] / tw[:, None])) + np.abs(np.log(hd[None] / th[:, None])))
        cost += cfg.class_penalty * (dcls[None] != tcls[:, None])

        travel = np.linalg.norm(Z[None] - last[:, None], axis=2)
        reach = cfg.max_speed * dt[:, None] + np.maximum(sd[None], np.maximum(tw, th)[:, None])
        cost[(d2 > cfg.gate_chi2) | (travel > reach)] = INF
        return cost

    def _associate(self, tracks, dets):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        C = self._cost_matrix(tracks, dets)
        r, c = linear_sum_assignment(C)
        matches = [(i, j) for i, j in zip(r, c) if C[i, j] < INF]
        mt = {i for i, _ in matches}
        md = {j for _, j in matches}
        return (matches, [i for i in range(len(tracks)) if i not in mt],
                [j for j in range(len(dets)) if j not in md])

    def update(self, dets, motion=None):
        """dets: list of {"box": [x1,y1,x2,y2], "conf": float, "cls": int}.
        motion: optional callable(box) -> bool giving pixel-level motion evidence (motion.py).
        Returns the list of tracks that were matched in this frame."""
        cfg = self.cfg
        self.frame += 1
        for t in self.tracks:
            t.kf.predict()
            t.now = self.frame

        high = [d for d in dets if d["conf"] >= cfg.high_conf]
        low = [d for d in dets if cfg.low_conf <= d["conf"] < cfg.high_conf]

        # Stage 1: every track vs confident detections
        m1, ut, ud = self._associate(self.tracks, high)
        matched = []
        for i, j in m1:
            self.tracks[i].update(high[j], self.frame, motion)
            matched.append(self.tracks[i])

        # Stage 2: leftover confirmed/lost tracks vs weak detections.
        # Small objects often drop below the confidence threshold for a frame or two;
        # letting known tracks claim them avoids fragmentation without creating false tracks.
        rest = [self.tracks[i] for i in ut if self.tracks[i].state != "tentative"]
        m2, _, _ = self._associate(rest, low)
        for i, j in m2:
            rest[i].update(low[j], self.frame, motion)
            matched.append(rest[i])

        # misses + deletion
        matched_ids = {id(t) for t in matched}
        alive = []
        for t in self.tracks:
            if id(t) not in matched_ids:
                t.misses += 1
                if t.state == "tentative":
                    if t.misses > cfg.tentative_max_miss:
                        continue
                else:
                    t.state = "lost"
                    cx, cy = t.kf.x[:2]
                    m = cfg.exit_margin
                    outside = not (-m <= cx <= self.W + m and -m <= cy <= self.H + m)
                    if t.misses > cfg.max_age or outside:
                        continue
            alive.append(t)
        self.tracks = alive

        # births: only from confident detections that nobody claimed
        for j in ud:
            self.tracks.append(Track(high[j], self.frame, cfg))
        return matched
