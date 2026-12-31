# Multi-Camera Tracking (MOT), Re-ID & Video Analytics Engine

High-throughput C++/CUDA/TensorRT multi-camera video analytics pipeline built for edge GPUs (RTX 4050 6 GB). Runs multi-stream RTSP decoding, YOLOv8n + EfficientNMS detection, BoT-SORT tracking, OSNet Re-ID, cross-camera Global ID hand-off, spatial analytics (zones/lines/dwell/KDE heatmaps), and WebSocket/RTSP outputs.

## Architecture
`RTSP Cameras (mediamtx) → NVDEC (NV12) → PGIE (YOLOv8n + EfficientNMS, interval=3) → Per-Camera BoT-SORT (Eigen KF + lapjv + CMC) → SGIE (OSNet 512-D Re-ID) → Global ID Manager (Eigen/FAISS) → Spatial Event Engine & KDE Heatmap → WebSocket JSON + Annotated RTSP`

## Build (RTX 4050 / CUDA 12.8 / TensorRT)
```bash
cmake --preset rtx4050
cmake --build --preset rtx4050
```

## Milestone Progress
- [x] **Step 0:** Phase 1 core transfer (`score_threshold=0.1` NMS, `max_batch=16`, NV12+pitch CUDA preprocess kernel)
- [ ] **Week 5 (Steps 1–4):** RTSP camera farm, GStreamer/NVDEC pipeline, 8-D Eigen Kalman Filter, `interval=3` prediction
- [ ] **Week 6 (Steps 5–7):** `lapjv`, ByteTrack, CMC, BoT-SORT, MOT17 TrackEval
- [ ] **Week 7 (Steps 8–11):** OSNet Re-ID, EMA fusion, Eigen vs. FAISS gallery, Cam1 → Cam2 Global ID hand-off
- [ ] **Week 8 (Steps 12–15):** Zones/lines/dwell/KDE heatmaps, WebSocket + RTSP out, scaling benchmarks & soak test

## Benchmarks *(populated in Steps 7–15)*
- Tracking (MOT17): *TBD*
- Re-ID & Gallery (Eigen vs. FAISS): *TBD*
- Multi-stream Scaling (1 → 10 cams): *TBD*
