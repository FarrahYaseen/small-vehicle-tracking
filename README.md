# Small Vehicle Detection & Tracking (10 FPS, 720p)

A VisDrone-trained YOLOv8s with **tiled inference** for detection, and a **tracker written from scratch** (numpy + scipy) designed for tiny, fast two-wheelers filmed at a low framerate.

**Video:** `data/input_720p10.mp4`, 35.9 s, 1280×720 @ 10 FPS (359 frames). Source: Pexels video 2955576, https://www.pexels.com/video/2955576/ (Pexels License, free to use). The original is 3840×2160 @ 29.97 FPS and was downsampled with `prepare_video.py`.
**Conditions in the clip:** a row of ~10 **parked motorbikes** that must be ignored, **tree canopy** occluding several roads, vehicles **entering and leaving** at all four edges, and **crossing flows** through the junction.

## Run
```bash
pip install -r requirements.txt
python prepare_video.py --src raw.mp4 --out data/input_720p10.mp4          # -> 1280x720, 10 FPS
python test_tracker.py                                                      # synthetic test: crossing, occlusion, parked row
python run.py --video data/input_720p10.mp4 --out_dir outputs --weights hf:mshamrai/yolov8s-visdrone/best.pt
# outputs/annotated.mp4 (coloured boxes + IDs = moving; grey "static" = ignored), tracks_mot.txt, stats.json
```

## Assumptions
- **Near-static camera.** The clip is shot from a hovering drone looking straight down. The camera moves < 0.1 px between frames and drifts about 18 px over the whole clip. Scene scale is about 10 px/m (a lane is ~35 px).
- **Small** = longest box side < 40 px. **100 %** of confident detections are small (median 19.7 px).
- **Moving** = two independent tests must both pass:
  1. **Displacement:** within the last 2 s (20 frames), the Kalman-filtered centre moved more than `max(30 px, 2 × box diagonal)`. A 2-s window, not "since birth", makes the slow drone drift harmless.
  2. **Pixel evidence** (`motion.py`): in at least 3 matched frames of that window, more than 4 % of the pixels in the box changed (> 30 grey levels) compared with 0.5 s earlier. Frames are blurred 5×5 first, and a ±1 px shift is tolerated, because drone wobble makes the sharp edges of 12-px bikes flicker. Calibrated on this clip: parked-bike boxes reach at most 2 % (99th percentile 0 %), moving bikes 6–24 %.

  The flag is sticky, so a bike that stops keeps its ID.
- Targets are the detector's two-wheeler classes (VisDrone `bicycle`, `motor`). Scooters count as `motor`.

## Detection and the small-object problem
**First attempt:** COCO-pretrained YOLO11s found **0 two-wheelers** in this footage, even with zoomed tiles. COCO motorbikes are photographed from street level, and a 12–20 px bike seen from straight above looks nothing like that. So I switched to **YOLOv8s trained on VisDrone** (`mshamrai/yolov8s-visdrone`, Hugging Face). VisDrone is a drone dataset full of tiny top-down `motor`/`bicycle` instances, and the model is small enough for one consumer GPU.
**Tiling:** resizing the 1280-px frame to a 640-px input would halve every bike. Instead the frame is cut into **6 overlapping 640×640 tiles at native resolution**, run as one batch, plus one full-frame pass. Boxes touching an inner tile edge are dropped, because the 160-px overlap guarantees any object under 160 px appears complete in the neighbouring tile. Everything is merged with class-agnostic NMS. The detection threshold is low (0.10) because the tracker filters out the noise. **Ablation:** tiling raises confident two-wheeler detections from **5,884 to 12,052 (2.05×)** (`--no_tiles`), at a cost of ~58 ms/frame.

## Tracker design
- **Motion model:** a constant-velocity Kalman filter on the box centre. Bikes (~20 px) move a median 9.7 px/frame, about half their length every frame, so IoU matching is useless. The velocity at birth is unknown, so its standard deviation starts at 12 px/frame. Measurement noise scales with box size, with a minimum of 2 px.
- **Association cost:** the Gaussian negative log-likelihood of the detection centre, Mahalanobis² + log det S. The log-det term stops uncertain coasting tracks from stealing detections. A |log size ratio| term and a *soft* class penalty are added, because bicycle and motor are often confused at this size; the class shown is a confidence-weighted vote. Detections are gated at χ² 99 % and assigned with the Hungarian algorithm. The cost matrix is vectorised in numpy.
- **Speed cap:** 25 px/frame (= 25 m/s, 90 km/h at 10 px/m). A track may only claim a detection within `25 px × frames since last seen` (+ one box size) of where it was last seen, and the velocity estimate is clamped to that speed.
- **Two-stage matching:** confident detections (≥ 0.35) are matched first. Weak detections (0.10–0.35) may only extend confirmed tracks, never start new ones, because tiny objects flicker below the threshold.
- **Birth and death:** a track is confirmed after 3 hits (0.3 s), and a tentative track dies after 1 miss. A confirmed track coasts for up to 15 frames (1.5 s) through occlusion, and its uncertainty grows with time, so the gate widens to reacquire the bike. A lost track predicted outside the frame is deleted immediately.
- **Render lag:** output is delayed by 1 s so that a track's earliest frames are drawn once it has proven it is moving. IDs are assigned only to displayed tracks, so they run 1..N without gaps.

## Results and throughput
| Metric | Value |
|---|---|
| Hardware | NVIDIA Tesla T4 (Google Colab), single GPU |
| Throughput, detect + track | **10.9 FPS** (detector 77.7 ms, tracker 14.0 ms per frame); 9.2 FPS end-to-end incl. video decode and rendering |
| Throughput without tiling | 31.2 FPS (detector 20.2 ms per frame) |
| Moving tracks reported | 134 |
| Stationary tracks correctly ignored | 24 |
| Median track duration · tracks < 1 s | 6.4 s · 1 |
| Speed, median · 95th percentile | 9.7 · 25.0 px/frame (the 95th percentile sits at the cap) |

**Evaluation choice:** there is no ground truth, so I use three checks. (a) **Count plausibility (Little's law):** about 30 moving bikes are on screen at once and the median track lasts 6.4 s, so about 30 × 35.9 / 6.4 ≈ 170 distinct bikes should pass. Reporting 134 means there is **no large over-segmentation**; if anything there are misses (see failure 2). (b) **Fragments:** only 1 track is shorter than 1 s. (c) **Manual review** of the annotated video at crossings, under trees, and at the parked row.

## Where it fails, and what I'd fix first
**Found and fixed during development.** The first run reported 160 "moving" tracks, showed parked bikes as moving, and had a 95th-percentile speed of 50 px/frame (~180 km/h, physically impossible, so wrong matches). Gates sized for larger objects caused the speeds; tuning them to the scene scale fixed that. A position-only moving test, and then a naive pixel test fooled by drone wobble, caused the parked-row errors; blurring plus shift tolerance fixed most of them.

**Remaining failures (seen in `annotated.mp4`):**
1. **Pedestrians detected as `motor`.** Around the kiosk and tree line (bottom right), people and stall objects get `motor` boxes. Because pedestrians really move, they pass both moving tests (e.g. IDs 99, 113, 114 near frame 331). The tracker cannot fix detector false positives.
2. **Tree-canopy occlusion longer than 1.5 s.** Bikes passing under the trees on the top-right and left roads disappear for longer than the coasting limit and come back with a new ID. Raising `max_age` would trade this for more wrong re-associations in dense traffic.
3. **Parked-row edge cases.** One or two bikes at the end of the parked row are occasionally labelled moving, when a person walks beside them or a passing bike's track hops into the row (e.g. ID 93 near frame 331).
4. **Long re-association jumps.** After coasting for several frames, a track may claim a detection up to `25 px × frames` away. A few trails show jumps of ~150 px, most likely onto a different object.
5. A drone that pans or flies (not just hovers) would break both moving tests, because no ego-motion compensation is done.

**With another week:** first, **fine-tune the detector** on ~500 labelled frames from this kind of footage, including hard negatives (pedestrians, stalls). That attacks failure 1, which no tracker can fix. Second, add a small appearance descriptor (colour histogram) so bikes can be reacquired after long tree occlusions (failure 2) and wrong long jumps can be rejected (failure 4). Third, label 300 frames to measure HOTA/IDF1 properly instead of relying on proxy checks.
