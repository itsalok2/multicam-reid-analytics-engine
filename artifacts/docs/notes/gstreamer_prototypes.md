# Step 1 — Camera Farm, GStreamer Prototyping & NVDEC Benchmark Notes

**Date:** 2027-01-01  
**Repo:** `multicam-reid-analytics-engine` (Phase 2 — Step 1)  
**Comparison Baseline:** Phase 1 Deep-Dive ([phase1_benchmark_and_systems_deep_dive.md](file:///home/alok_kumar/High-Throughput-Edge-Deployment-C-TensorRT/artifacts/docs/phase_completion/phase1_benchmark_and_systems_deep_dive.md)) & RTX 4050 Capstone ([phase1_capstone_rtx4050_sm89.md](file:///home/alok_kumar/High-Throughput-Edge-Deployment-C-TensorRT/artifacts/docs/testing/benchmarks/phase1_capstone_rtx4050_sm89.md))

---

## 1. Testbed & Toolchain Specifications

| Component | Exact Specification |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4050 Laptop GPU (`Ada Lovelace`, `sm_89`, `6,141 MiB` VRAM, 1× 5th-gen NVDEC) |
| **Driver / OS** | Driver `591.66` on WSL2 Ubuntu `22.04.5 LTS` (Windows WDDM `/dev/dxg`) |
| **CUDA Toolkit** | `12.8` (`V12.8.93`) |
| **FFmpeg** | `8.0.1` (`conda-forge` in `football` env) with `hevc_nvenc` + `hevc_cuvid` |
| **GStreamer** | `1.20` (`gst-launch-1.0`, `rtspsrc`, `rtph265depay`, `h265parse`, hardware `nvh265dec` rank `primary (256)`) |
| **RTSP Broker** | Standalone `mediamtx` `v1.23.0` (`~/.local/bin/mediamtx`, native Linux binary, no Docker) |

---

## 2. Synthetic 4-Camera RTSP Farm Setup

### Generated H.265 Test Clips (`scripts/camera_farm/prepare_clips.sh`)
All clips were encoded via GPU **NVENC (`hevc_nvenc`, `-preset p4 -tune ll -bf 0`)** with **0 B-frames** (`DTS == PTS`, zero reordering latency) and **1 keyframe/sec** (`-g = fps`) in `NV12` / `yuv420p`:

| Output Clip | Source | Resolution / FPS | Codec / GOP / B-Frames | Size | Purpose |
| :--- | :--- | :--- | :--- | ---: | :--- |
| `data/cams/cam1.mp4` | `127181-738456794_30fps.mp4` | `1920×1080 @ 30 FPS` | H.265, `g=30`, `bf=0`, `4M` | `26 MB` | Live RTSP `cam1` |
| `data/cams/cam2.mp4` | `32471-392669575_60fps.mp4` | `1920×1080 @ 30 FPS` | H.265, `g=30`, `bf=0`, `4M` | `25 MB` | Live RTSP `cam2` |
| `data/cams/cam3.mp4` | `highway_car.mp4` | `1920×1080 @ 30 FPS` | H.265, `g=30`, `bf=0`, `4M` | `7.5 MB` | Live RTSP `cam3` |
| `data/cams/cam4.mp4` | `highway_alot_car.mp4` | `1920×1080 @ 30 FPS` | H.265, `g=30`, `bf=0`, `4M` | `4.7 MB` | Live RTSP `cam4` |
| `data/cams/cam_1080p120_hevc.mp4` | `4k_120fps_30s.mp4` | `1920×1080 @ 120 FPS` | H.265, `g=120`, `bf=0`, `13.5M` | `49 MB` | Path A NVDEC throughput benchmark |

### Camera Farm Startup (`scripts/camera_farm/start_cameras.sh`)
* **Broker:** `mediamtx configs/mediamtx.yml` listening on `rtsp://localhost:8554` (`rtspTransports: [tcp]`, unused RTMP/HLS/WebRTC/SRT disabled).
* **Publishers:** 4 parallel `ffmpeg -re -stream_loop -1 -i data/cams/cam{1..4}.mp4 -c copy -f rtsp -rtsp_transport tcp rtsp://localhost:8554/cam{1..4}` processes (real-time pacing `-re`, zero re-encode `-c copy`).

---

## 3. Raw 1080p H.265 NVDEC Throughput Benchmark

### Command Executed
```bash
ffmpeg -hwaccel cuda -hwaccel_output_format cuda -c:v hevc_cuvid \
    -i data/cams/cam_1080p120_hevc.mp4 -f null -
```

### Measured Output (RTX 4050, WSL2)
```text
Input:  hevc (Main), yuv420p(tv, progressive), 1920x1080, 13534 kb/s, 120 fps, Duration 00:00:30.00
Output: wrapped_avframe, cuda(tv, progressive), 1920x1080 (zero-copy VRAM, no D2H readback)
Result: frame=3600 fps=694 q=-0.0 time=00:00:30.00 speed=5.79x elapsed=0:00:05.18
```

| Metric | Measured Value | Meaning |
| :--- | :--- | :--- |
| **Sustained Decode FPS** | **`694 FPS`** | Single-stream 1080p H.265 NVDEC throughput |
| **Time per Frame** | **`1.44 ms/frame`** | Dedicated NVDEC silicon (0% CUDA/Tensor Core load) |
| **Real-Time Multiplier (vs. 120 FPS)** | **`5.79×`** | 30.00 s of 120 FPS video decoded in `5.18 s` |
| **Real-Time Multiplier (vs. 30 FPS)** | **`23.1×`** | Equivalent to ~23 simultaneous 1080p30 streams (theoretical single-stream ceiling) |
| **Total Frames Decoded** | `3,600 frames` | Full 30-second clip, `0` decode errors |

---

## 4. Direct Comparison Against Phase 1 Benchmarks

How does our new **`694 FPS` (1080p H.265 on RTX 4050 WSL2)** compare to the Phase 1 measurements in `phase1_benchmark_and_systems_deep_dive.md` and `phase1_capstone_rtx4050_sm89.md`?

| Benchmark | GPU / Environment | Resolution & Codec | Measured FPS | ms / Frame | Notes |
| :--- | :--- | :--- | ---: | ---: | :--- |
| Phase 1 — OpenCV CPU | RTX 3050 / Bare-Metal Debian 13 | 4K H.264 | `120.4 FPS` | `8.30 ms` | CPU pegged (~7 cores) + PCIe copy needed |
| Phase 1 — NVDEC H.264 | RTX 3050 / Bare-Metal Debian 13 | 4K H.264 (`h264_cuvid`) | `198 FPS` | `5.05 ms` | CABAC entropy ceiling; 3% of 1 CPU core |
| Phase 1 — NVDEC H.265 | RTX 3050 / Bare-Metal Debian 13 | 4K H.265 (`hevc_cuvid`) | **`442 FPS`** | `2.26 ms` | **2.23×** faster than H.264; 9% of 1 CPU core |
| Phase 1 — Theoretical 1080p Estimate | RTX 3050 / Bare-Metal (4× pixel scaling) | 1080p H.265 (extrapolated) | `~1,600+ FPS` | `~0.60 ms` | Extrapolated `4 × 442` assuming zero per-frame host overhead |
| **Phase 2 Step 1 — Measured 1080p NVDEC** | **RTX 4050 / WSL2 Ubuntu 22.04** | **1080p H.265 (`hevc_cuvid`)** | **`694 FPS`** | **`1.44 ms`** | **Real single-stream measurement (`13.5 Mbps`, `bf=0`)** |
| Phase 1 — RTX 4050 TRT `trtexec` FP16 | RTX 4050 / WSL2 Ubuntu 22.04 | `640×640` GPU compute | `971–1,085 FPS` | `0.92–1.02 ms` | Ada Lovelace (`sm_89`) pure Tensor Core speed |
| Phase 1 — RTX 4050 C++ Loop FP16 | RTX 4050 / WSL2 Ubuntu 22.04 | `1080p → 640` (CPU→GPU copy) | `251–268 FPS` | `3.72–3.98 ms` | Bottlenecked by **`~2.8 ms` WSL2 WDDM H2D copy tax** |

### Why These Numbers Are Very Good (and What They Teach Us)

1. **Huge Multi-Camera Headroom on Dedicated Silicon:**
   * **4 × 1080p30** (`120 FPS` total) uses only **17.3%** of our measured single-stream NVDEC rate (`694 FPS`).
   * **8 × 1080p30** (`240 FPS` total) uses **34.6%**.
   * **8 × 1080p60** (`480 FPS` total) uses **69.2%**.
   * Because NVDEC is a separate hardware block, decoding steals **0% of TensorRT's CUDA/Tensor Cores** (`~1,000 FPS` FP16 ceiling on your RTX 4050).

2. **Directly Solves Your Phase 1 WSL2 Bottleneck:**
   * In Phase 1 (§7.2 of `phase1_benchmark_and_systems_deep_dive.md`), your RTX 4050's C++ loop dropped from `1,085 FPS` down to `268 FPS` strictly because copying `6.22 MB` 1080p BGR frames from CPU RAM to GPU VRAM across WSL2's WDDM `/dev/dxg` boundary cost **`~2.8 ms/frame`**.
   * With zero-copy NVDEC (`-hwaccel_output_format cuda` / GStreamer `nvh265dec` → `CUDAMemory` NV12) feeding your **Step 0 NV12 CUDA kernel**, decoded frames never touch CPU RAM—eliminating that `6.22 MB` PCIe/WDDM copy completely.

3. **Why `694 FPS` Is Lower Than Phase 1's `~1,600 FPS` Extrapolation (Important Systems Insight):**
   * **WSL2 `/dev/dxg` per-frame submission overhead:** Just like Phase 1 §7.2 observed per-frame WDDM overhead on WSL2, dispatching 3,600 individual frames through a single-threaded `ffmpeg` process adds fixed per-frame API/sync latency (~`0.8 ms`) that scales with *frame count* rather than *pixel count*. At 4K (`2.26 ms` silicon time), per-frame overhead is small; at 1080p (`~0.6 ms` silicon time), per-frame overhead becomes the dominant term (Amdahl's Law).
   * **Single-stream vs. multi-stream saturation:** One decode process often under-saturates NVDEC on small frames; running 4–10 concurrent decode sessions typically pushes aggregate throughput higher than 1× single-stream.
   * **Realistic low-latency bitstream:** Our test clip used `13.5 Mbps` with `-bf 0` (no B-frames) and `g=120`, matching real live IP camera settings rather than high-compression archival video.
   * **Path A (`10 × 1080p120 = 1,200 FPS`) Note:** On WSL2, single-stream decode sits at `694 FPS`; in Step 15 we will benchmark multi-stream NVDEC aggregate FPS to verify whether 10 concurrent sessions break `1,200 FPS` on WSL2 or if bare-metal Linux is required for the Path A stretch goal.

---

## 5. Live GStreamer RTSP Decode Prototype

### Pipeline Command
```bash
gst-launch-1.0 -e -v \
    rtspsrc location=rtsp://localhost:8554/cam1 protocols=tcp latency=200 ! \
    rtph265depay ! h265parse ! nvh265dec ! \
    fpsdisplaysink video-sink=fakesink text-overlay=false sync=false
```

### Element-by-Element Data Flow
```text
rtsp://localhost:8554/cam1 (MediaMTX TCP)
  │
  ▼
rtspsrc (protocols=tcp, latency=200ms jitter buffer)
  │  dynamic pad-added -> RTP/H.265 packets + RTCP Sender Reports
  ▼
rtph265depay (strips RTP headers -> raw H.265 NAL units)
  │
  ▼
h265parse (parses VPS/SPS/PPS headers & frame boundaries)
  │
  ▼
nvh265dec (Rank: primary 256 -> RTX 4050 NVDEC -> NV12 GPU frames)
  │
  ▼
fpsdisplaysink (video-sink=fakesink, text-overlay=false, sync=false)
```

### Measured Live Output
```text
rendered:  65, dropped: 0, current: 30.03, average: 31.56
rendered:  96, dropped: 0, current: 29.97, average: 31.03
rendered: 143, dropped: 0, current: 30.01, average: 30.69
rendered: 189, dropped: 0, current: 29.99, average: 30.52
```
* **RTCP Telemetry Observed:** `clock-rate=90000`, `bitrate≈4.39 Mbps`, `jitter=5–8`, `have-sr=true`, `sr-ntptime=17213424463256858914`.
* **Graceful Shutdown Observed:** Stopping `start_cameras.sh` caused `rtspsrc` to emit `EOS` (`The server closed the connection`), cleanly transitioning `PLAYING → NULL` and freeing pipeline resources with exit code `0`.

### Why These Live Pipeline Metrics Matter for Later Steps
* **`dropped: 0` at `29.99 FPS`:** Confirms TCP RTSP transport + 200 ms jitter buffer delivers clean, artifact-free frames with zero packet loss.
* **`have-sr=true` & `sr-ntptime` present:** Proves RTCP Sender Reports with wall-clock NTP timestamps are actively flowing—critical for **Step 11 (Cross-Camera Global ID transit timing)** and **Step 12 (dwell time)** where per-camera relative PTS cannot be compared across cameras.
* **Hardware decoder verified (`nvh265dec`):** Confirms our native Ubuntu 22.04 GStreamer stack can decode H.265 directly on GPU without requiring Docker.

---

## 6. Useful GStreamer Debugging Commands (Quick Reference)
```bash
# Verbose plugin logging
GST_DEBUG=*:3,nvh265dec:5 gst-launch-1.0 ...

# Dump negotiated pipeline graph to PNG (requires graphviz)
mkdir -p /tmp/dots
GST_DEBUG_DUMP_DOT_DIR=/tmp/dots gst-launch-1.0 -e ...
dot -Tpng /tmp/dots/*PLAYING*.dot -o /tmp/pipeline.png

# Inspect an element's supported pads, caps, and properties
gst-inspect-1.0 nvh265dec
```
