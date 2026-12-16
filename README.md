# Small Vehicle Detection & Tracking (720p, 10 FPS)

VisDrone YOLOv8s with tiled inference + a tracker written from scratch (numpy/scipy).
**Video:** `Data/input_720p10.mp4`, 35.9 s, top-down hovering-drone shot. Source: [Pexels 2955576](https://www.pexels.com/video/2955576/) (free licence), downsampled from 4K/30 FPS with `prepare_video.py`. **Conditions:** a row of parked motorbikes, tree occlusion, bikes entering/leaving, crossing flows.

**Run:** `pip install -r requirements.txt`, then
`python run.py --video Data/input_720p10.mp4 --out_dir Output --weights hf:mshamrai/yolov8s-visdrone/best.pt`
Outputs: `Output/annotated.mp4` (colour = moving + ID, grey = ignored static), `tracks_mot.txt`, `stats.json`. Test: `python test_tracker.py`.

## Assumptions
- **Small:** longest box side < 40 px. All detections qualify (median 19.7 px). Camera is near-static (< 0.1 px/frame); scale is ~10 px/m.
- **Moving:** both tests must pass within the last 2 s. (1) The Kalman centre moved > max(30 px, 2 × box diagonal). (2) Pixel evidence: > 4 % of box pixels changed versus 0.5 s earlier (blurred, ±1 px shift-tolerant), in ≥ 3 frames. Measured: parked bikes ≤ 2 %, moving 6–24 %. The flag is sticky, so a bike that stops keeps its ID.

## Detection
COCO YOLO11s found **0 bikes** top-down; it learned motorbikes from street level. I switched to **YOLOv8s trained on VisDrone** (drone footage with tiny `motor`/`bicycle` classes). **Small objects:** 6 overlapping 640×640 tiles at native resolution plus one full-frame pass, boxes cut by inner tile edges dropped, class-agnostic NMS, low threshold (0.10). Tiling raised detections **5,884 → 12,052**.

## Tracker
- **Motion model:** constant-velocity Kalman filter on the box centre. Bikes move ~half their length per frame, so IoU is useless.
- **Association cost:** Mahalanobis² + log det S (Gaussian NLL), plus a size term and a soft class term; χ² 99 % gate; Hungarian assignment.
- **Speed cap:** 25 px/frame (≈ 90 km/h at this scale). It stops coasting tracks from jumping to another bike.
- **Two-stage matching:** detections ≥ 0.35 first; weak ones (0.10–0.35) only extend confirmed tracks.
- **Birth/death:** confirmed after 3 hits; tentative tracks die after 1 miss; confirmed tracks coast 1.5 s, or are deleted at once when predicted to leave the frame.

## Results (Tesla T4, Colab)
**10.9 FPS** detect + track (detector 77.7 ms, tracker 14.0 ms per frame); 31 FPS without tiling. **134** moving tracks, **24** static tracks ignored, median duration 6.4 s, 1 track < 1 s. With no ground truth, as a sanity check: ~30 bikes on screen × 35.9 s / 6.4 s ≈ 170 expected, so there is no over-segmentation.

## Known limitations
1. **Pedestrians near the kiosk are detected as `motor`** and pass the moving tests. This is a detector error.
2. **Tree occlusion longer than 1.5 s** creates a new ID.
3. **End of the parked row:** a bike is occasionally labelled moving when someone walks past.
4. **Long re-association jumps** after coasting (~150 px).
5. A panning drone would break both moving tests.

*Fixed during development:* the first run reported impossible speeds (~180 km/h) and showed parked bikes as moving. I fixed this by tuning the gates to the scene scale and adding the pixel test.
**If I had another week, what I would improve first:** fine-tuning the detector with pedestrian hard negatives (addresses 1), then appearance features for re-identification (addresses 2 and 4), then labelling 300 frames to measure HOTA/IDF1.
