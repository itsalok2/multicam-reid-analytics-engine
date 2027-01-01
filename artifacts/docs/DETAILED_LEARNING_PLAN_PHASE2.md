# Phase 2: Multi-Camera Tracking (MOT), Re-ID & Video Analytics
## Step-by-Step Learning Plan (Weeks 5–8)

This plan organizes Phase 2 into **16 focused milestones (Step 0 → Step 15)** building directly on Phase 1. Tightly coupled theory and implementation tasks are grouped into single milestones so you move faster without losing any technical depth.

Every step uses a compact structure:
* **Track / Time:** A = Systems, B = Math/Models, W = Weekend Integration + rough hour estimate.
* **Objective & Connection:** what you build and how it feeds later steps.
* **Core Design / Commands / Math:** exact equations, configs, and snippets needed.
* **Small Details & Gotchas:** the subtle edge cases that cause most debugging time.
* **Done When & Target Files:** a measurable checkpoint and exact repo paths.

> **Phase 2 Goal (from the curriculum):** Run 4–8 RTSP feeds at once on the local 6 GB GPU, keep object IDs stable through occlusion, and re-identify people/vehicles as they move between non-overlapping cameras.
> **Stretch Goal (Path A):** 10 × 1080p @ 120 FPS using H.265 sub-streams, `batch=10`, `interval=3`, and Kalman prediction on skipped frames.

---

## Big Picture — What You Are Building

A real-time, C++/CUDA **Multi-Camera AI Video Analytics Engine** running on a single 6 GB GPU:
* **Multi-camera ingest:** 4–10 live H.265 RTSP feeds decoded on hardware NVDEC directly into GPU VRAM (zero CPU pixel copies).
* **End-to-end demo:** A person enters **Cam 1** → gets **Global ID #42** → steps into a monitored zone → a live **dwell timer** starts, a **JSON alert** pushes instantly over WebSocket to a browser dashboard, and a **KDE heatmap** tracks hotspots. When they leave Cam 1 and appear in **Cam 2** (non-overlapping) seconds later, Re-ID recognizes them and **keeps Global ID #42**.
* **Outputs:** Tiled annotated RTSP video (NVENC) for human viewing + live WebSocket JSON events for dashboards/alerts/downstream agents.

| Week | Steps | What You Build | Core Outcome |
| :--- | :---: | :--- | :--- |
| **Bridge** | **0** | Phase 1 fixes (NMS `0.1`, `max_batch=16`, NV12 CUDA kernel) | Prepares detector & preprocess for multi-cam NVDEC + ByteTrack |
| **Week 5** | **1–4** | Camera Farm + GStreamer/DeepStream + 8-D Eigen Kalman Filter | Live RTSP ingest + Kalman box prediction on skipped frames (`interval=3` → 4× GPU speedup) |
| **Week 6** | **5–7** | Vendored `lapjv` + ByteTrack + Camera Motion Comp (CMC) + BoT-SORT | Occlusion- and camera-motion-resistant tracking, benchmarked on MOT17 (HOTA/IDF1/MOTA) |
| **Week 7** | **8–11** | OSNet Re-ID + Vector Gallery (Eigen vs. FAISS) + Global ID Manager | 512-D GPU crop embeddings + cross-camera Global ID hand-off with travel-time rules |
| **Week 8** | **12–14** | Zones, Line Crossing, Dwell, KDE Heatmaps + WebSocket & RTSP Out | Business event engine, live JSON streaming, and NVENC annotated video |
| **Wrap-up** | **15** | Nsight Profiling, 1→10 Stream Scaling & 2-Hour Soak Test | Bottleneck analysis, disconnect resilience, zero leaks, and portfolio demo |

---

## Part I — Orientation (Read First)

### I.1 What You Already Have From Phase 1 (Reused in Phase 2)

| Phase 1 Asset | File | Reused in Phase 2 As |
| :--- | :--- | :--- |
| `CUDA_CHECK` macro | `include/common/error_handling.hpp` | Every new `.cu`/`.cpp` file |
| Pinned / device RAII buffers | `include/memory/*.hpp` | Re-ID crop batches and embedding buffers |
| Fused letterbox + normalize kernel | `src/preprocess/cuda_preprocess.cu` | Template for the **NV12 → RGB** kernel and the **batched ROI crop** kernel (Re-ID) |
| `NormParams` (mean/std already supported) | `include/preprocess/cuda_preprocess.cuh` | OSNet needs ImageNet mean/std rather than plain `/255` |
| `TensorRTEngine` (dynamic batch profiles) | `include/engine/trt_engine.hpp` | Detector at `batch=4..10` and the Re-ID engine at a dynamic crop batch |
| `EfficientNMS_TRT` ONNX | `scripts/onnx_surgery_efficient_nms.py` | Detector for DeepStream (needs a **custom bbox parser**, Step 2) |
| NVDEC H.265 measurements (`442 FPS` 4K on RTX 3050) | `artifacts/docs/phase_completion/*.md` | Capacity math for the multi-stream design |

### I.2 Target Architecture at the End of Phase 2

```mermaid
flowchart LR
    subgraph CAMS["Camera Farm (mediamtx RTSP)"]
        C1["cam1 H.265 1080p"]
        C2["cam2"]
        CN["camN"]
    end
    C1 --> DEC["nvurisrcbin / nvv4l2decoder (NVDEC, zero-copy NVMM)"]
    C2 --> DEC
    CN --> DEC
    DEC --> MUX["nvstreammux batch=N"]
    MUX --> PGIE["nvinfer PGIE YOLOv8n + EfficientNMS (interval=3)"]
    PGIE --> PROBE["C++ Probe: per-camera BoT-SORT (Eigen KF + lapjv + CMC)"]
    PROBE --> SGIE["nvinfer SGIE OSNet Re-ID (512-D embeddings)"]
    SGIE --> GID["Global ID Manager (FAISS / cosine gallery + spatio-temporal rules)"]
    GID --> EVT["Event Engine: zones, lines, dwell, KDE heatmap"]
    EVT --> WS["JSON over WebSocket"]
    GID --> OSD["nvmultistreamtiler + nvdsosd"]
    OSD --> ENC["nvv4l2h264enc (NVENC)"]
    ENC --> OUT["RTSP out via mediamtx"]
```

### I.3 Weekly Rhythm (15 h/week, same 40/40/20 split as Phase 1)

| Week | Track A — Systems (~6 h) | Track B — Math & Models (~6 h) | Weekend Integration (~3 h) |
| :--- | :--- | :--- | :--- |
| **Bridge (~4 h)** | **Step 0:** Phase 1 fixes + environment setup | — | — |
| **Week 5** | **Steps 1–2:** Camera farm, GStreamer, DeepStream C++ app, NMS parser, `NvDsBatchMeta` | **Step 3:** 8-D Kalman filter (theory + Eigen) & Mahalanobis gating | **Step 4:** Kalman-predicted boxes on skipped frames (`interval=3`) |
| **Week 6** | **Step 5 (part):** Vendored `lapjv` wrapper + IoU utilities | **Steps 5–6:** ByteTrack lifecycle, CMC, BoT-SORT assembly | **Step 7:** MOT17 TrackEval harness + live BoT-SORT in DeepStream probe |
| **Week 7** | **Steps 9 (part), 10:** Re-ID TRT/SGIE + crop kernel, Eigen vs. FAISS gallery | **Steps 8–9:** Metric learning, OSNet export, quality gating & EMA fusion | **Step 11:** Global ID Manager + Cam1 → Cam2 hand-off demo |
| **Week 8** | **Step 13:** WebSocket JSON streaming & annotated RTSP output (OSD/NVENC) | **Step 12:** Geometry, event engine (zones/lines/dwell) & KDE heatmaps | **Step 14:** Full system integration (`multicam_app`) |
| **Wrap-up** | **Step 15:** Profiling & scaling (Path A), soak testing, Docker & portfolio deliverable | — | *(Included in Step 15)* |

### I.4 Proposed Directory Layout (Same Repo, New Modules)

```text
include/
  video/        ds_pipeline.hpp, ds_meta_utils.hpp, fps_meter.hpp
  tracking/     box_utils.hpp, kalman_filter.hpp, matching.hpp, strack.hpp,
                byte_tracker.hpp, gmc.hpp, bot_sort.hpp
  reid/         embedding_bank.hpp, gallery.hpp, global_id_manager.hpp
  analytics/    geometry.hpp, event_engine.hpp, heatmap.hpp
  io/           event_publisher.hpp, json_schema.hpp
src/            (matching .cpp / .cu files, plus src/deepstream/nvdsparsebbox_efficient_nms.cpp)
third_party/    lapjv/ (vendored C++ Jonker-Volgenant solver)
apps/           multicam_app.cpp, mot_eval_runner.cpp
configs/        deepstream/*.txt, mediamtx.yml, zones/cam*.json, tracker.yaml
scripts/        camera_farm/, reid/, eval/
tests/          test_kalman.cpp, test_lapjv.cpp, test_geometry.cpp, ...
docker/         Dockerfile.deepstream
```

### I.5 Five Rules for All of Phase 2

1. **One box format per boundary.** Formats: `xyxy` (NMS output, IoU), `tlwh` (MOT files, DeepStream `rect_params`), `xyah` (DeepSORT/ByteTrack Kalman), and `xywh`-center (BoT-SORT Kalman). Convert *only* in `box_utils.hpp`.
2. **Never block a GStreamer streaming thread.** Pad probes may run the tracker (< 1 ms). Networking, disk I/O, and JSON serialization go to a worker thread via a bounded queue.
3. **Use media time, not wall-clock time.** Use buffer PTS / NTP timestamps for dwell time and cross-camera timing, and `std::chrono::steady_clock` for benchmarks (`high_resolution_clock` jumped backwards on WSL2 in Phase 1).
4. **Keep algorithms separate from I/O.** Validate every tracker component offline (image folders + MOT17) before plugging it into the live pipeline.
5. **Measure every stage.** End each step with concrete numbers: ms/frame, FPS/stream, HOTA/IDF1, Rank-1/mAP, or NVDEC/NVENC %.

---

## Part II — The 16 Milestones

---

### Step 0: Phase 1 Carry-Over Fixes & Phase 2 Environment
* **Track / Time:** Bridge • ~4 h
* **Objective & Connection:** Apply six Phase 1 engine fixes required for multi-camera tracking, and install DeepStream (Docker), Eigen, OpenCV, GStreamer dev headers, and RTSP tooling. Every later step depends on this baseline.
* **Carry-over fixes (do all six):**
  1. **Re-graft NMS with `score_threshold: 0.1`** in `scripts/onnx_surgery_efficient_nms.py` → save as a **new** file `yolov8n_efficient_nms_t010.onnx` (keeps Phase 1 benchmarks reproducible; `0.25` deletes the 0.1–0.25 boxes ByteTrack Stage 2 needs for occlusion recovery). Delete the duplicate `num_detections` line (line 10).
  2. **Raise `max_batch` from `4` → `16`** (`opt_batch` = camera count) in `EngineBuildConfig` (`include/engine/trt_engine.hpp`).
  3. **Real INT8 calibration data:** point the Phase 1 calibrator at 300–500 real frames from your camera footage (otherwise run FP16 only).
  4. **NV12 input kernel:** NVDEC outputs **NV12** (Y plane + half-res interleaved UV plane), not BGR. Add `launch_fused_preprocess_nv12_kernel(...)` accepting **`pitch`** (row stride in bytes ≠ width on NVDEC surfaces).
  5. **Pick one context strategy:** either one `IExecutionContext` per slot or a single *batched* context—never share one context across concurrent streams (Phase 1 Bug 2).
  6. **Configurable class filtering** (COCO `0`=person, `2`=car, `3`=motorcycle, `5`=bus, `7`=truck).
* **Environment setup (Debian 13 host):**
  ```bash
  sudo apt install -y libeigen3-dev libopencv-dev nlohmann-json3-dev libgtest-dev libboost-dev \
       gstreamer1.0-tools libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
       libgstreamer-plugins-bad1.0-dev libgstrtspserver-1.0-dev gstreamer1.0-rtsp
  # Install NVIDIA Container Toolkit from NVIDIA's apt repo, then:
  sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
  docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi   # must print RTX 3050
  ```
* **Small Details & Gotchas:**
  * **DeepStream doesn't run natively on Debian 13** (Ubuntu 22.04/24.04 only)—run it inside NVIDIA's NGC container.
  * **Match DeepStream to your driver (`550.163.01`):** DS 7.0 (`nvcr.io/nvidia/deepstream:7.0-gc-triton-devel`, CUDA 12.2, TRT 8.6) works on 535+ drivers; DS 7.1+ requires driver ≥ 560 (GeForce cards lack CUDA forward-compat). Use the `devel` tag for custom `.so` headers.
  * **TRT engines don't transfer across versions:** host TRT 10.7 engines won't load in TRT 8.6. Keep them in `artifacts/ds_engines/` and let `nvinfer` build from ONNX. Your Phase 1 C++ compiles on TRT 8.6 (`enqueueV3`/`setTensorAddress`/`setMemoryPoolLimit` exist since TRT 8.5, and `#if NV_TENSORRT_MAJOR < 11` guards work).
  * Use the **FP32-weights** opset 17 ONNX in DeepStream with `network-mode=2` (FP16)—not the TRT 11 strongly-typed FP16 ONNX.
  * `libgstnvcodec.so` (from `gst-plugins-bad`) is already on the host (`nvh264dec`/`nvh265dec` → CUDA memory) for the optional non-DeepStream path (Step 2b).
* **Done When:** `nvidia-smi` works inside the DeepStream container, `deepstream-app --version-all` prints versions, and `yolov8n_efficient_nms_t010.onnx` shows `score_threshold=0.1` in Netron.
* **Target Files:** `scripts/onnx_surgery_efficient_nms.py`, `include/engine/trt_engine.hpp`, `src/preprocess/cuda_preprocess.cu`, `docker/Dockerfile.deepstream`

---

## WEEK 5 — GStreamer / DeepStream vs. State Estimation (Kalman Filters)

---

### Step 1: Video Streaming Fundamentals, Synthetic Camera Farm & GStreamer Basics
* **Track / Time:** A • ~3.5 h
* **Objective & Connection:** Master H.264/H.265/RTSP/NV12 fundamentals, simulate 4–10 controllable IP cameras locally with **mediamtx** + **ffmpeg**, and prototype decoding pipelines with `gst-launch-1.0`. Every pipeline from Step 2 to Step 15 reads from these RTSP URLs.
* **Core Concepts:**
  * **Bitstreams & RTSP:** NAL units + VPS/SPS/PPS headers (decoder needs headers + keyframe to start); **GOP** (`-g = fps` for 1 keyframe/sec); disable **B-frames** (`-bf 0`) to avoid latency and PTS ≠ DTS reordering; **RTSP** (DESCRIBE/SETUP/PLAY) → **SDP** → **RTP** (media) + **RTCP** (NTP sync).
  * **NV12 layout:** `W×H` Y plane + `W×H/2` interleaved UV = **1.5 bytes/px** (1080p NV12 = 3.11 MB vs. 6.22 MB BGR).
  * **GStreamer model:** **Elements** (decoder, muxer), **Pads** (src/sink; dynamic `pad-added` for `rtspsrc`/`uridecodebin`), **Caps** (`video/x-raw(memory:NVMM),format=NV12`), **Bins**, **Bus** (errors/EOS), **States** (`NULL → READY → PAUSED → PLAYING`), and **`queue`** (thread boundaries so slow stages don't stall upstream).
* **Commands:**
  ```bash
  # 1. Start RTSP broker
  docker run -d --name mediamtx --network host bluenviron/mediamtx:latest
  # 2. Prepare 1080p H.265 camera clips (NVENC, 1 keyframe/s, no B-frames)
  ffmpeg -y -hwaccel cuda -hwaccel_output_format cuda -i data/4k_120fps_30s.mp4 \
    -vf scale_cuda=1920:1080 -c:v hevc_nvenc -preset p4 -tune ll -g 120 -bf 0 \
    -b:v 8M data/cams/cam_1080p120_hevc.mp4
  # 3. Stream live in a loop (-re = real-time pace, -c copy = zero re-encode)
  ffmpeg -re -stream_loop -1 -i data/cams/cam_1080p120_hevc.mp4 -c copy \
    -f rtsp -rtsp_transport tcp rtsp://localhost:8554/cam1
  # 4. Prototype GStreamer decode on host
  gst-launch-1.0 -e rtspsrc location=rtsp://localhost:8554/cam1 protocols=tcp latency=200 ! \
    rtph265depay ! h265parse ! nvh265dec ! fpsdisplaysink video-sink=fakesink text-overlay=false sync=false -v
  ```
* **Small Details & Gotchas:**
  * Always pass **`-re`** to ffmpeg (otherwise it floods at disk speed) and **`-rtsp_transport tcp`** on localhost (UDP drops packets → smeared frames).
  * Use **distinct clips or `-ss` offsets** per camera for Re-ID tests so cross-camera matching isn't trivially identical. Simulate Path A dual-streams with `/cam1_main` (4K) + `/cam1_sub` (1080p). Verify with `ffprobe -rtsp_transport tcp ...`.
  * Set **`sync=false`** when benchmarking GStreamer sinks; use `-e` so MP4 outputs finalize cleanly on Ctrl+C; `rtspsrc latency` (100–300 ms) controls the jitter buffer.
  * Debugging tools: `GST_DEBUG=*:3,nvinfer:5` and `GST_DEBUG_DUMP_DOT_DIR=/tmp/dots` + `dot -Tpng` to visualize negotiated graphs.
* **Done When:** `cam1..cam4` play cleanly in `ffplay`; 1080p H.265 NVDEC throughput is measured (`ffmpeg -hwaccel cuda -hwaccel_output_format cuda -c:v hevc_cuvid -i data/cams/cam_1080p120_hevc.mp4 -f null -` vs. Phase 1's ~1,600 FPS estimate); and you can explain every negotiated cap from `gst-launch-1.0 -v`.
* **Target Files:** `scripts/camera_farm/prepare_clips.sh`, `scripts/camera_farm/start_cameras.sh`, `configs/mediamtx.yml`, `docs/notes/gstreamer_prototypes.md`

---

### Step 2: DeepStream Multi-Stream C++ App, Custom EfficientNMS Parser & `NvDsBatchMeta`
* **Track / Time:** A • ~3 h (+ engine build)
* **Objective & Connection:** Run YOLOv8n + `EfficientNMS_TRT` inside DeepStream across 4 RTSP streams using a custom C++ bbox parser `.so`, then replace `deepstream-app` with your own C++ executable (`multicam_app.cpp`) that attaches a PGIE src pad probe to walk `NvDsBatchMeta`. This probe hosts tracking (Steps 4, 7), Re-ID (Step 9), and analytics (Step 14).
* **PGIE config (`configs/deepstream/pgie_yolov8n.txt`):**
  ```ini
  [property]
  gpu-id=0
  onnx-file=/workspace/artifacts/onnx_files/yolov8n_efficient_nms_t010.onnx
  model-engine-file=/workspace/artifacts/ds_engines/yolov8n_b4_fp16.engine
  batch-size=4                  # matches nvstreammux batch-size
  network-mode=2                # 0=FP32, 1=INT8, 2=FP16
  num-detected-classes=80
  gie-unique-id=1
  process-mode=1                # primary (full frame)
  network-type=0                # detector
  cluster-mode=4                # no clustering (NMS is already inside the engine)
  maintain-aspect-ratio=1
  symmetric-padding=1           # centered YOLO letterbox
  net-scale-factor=0.0039215697906911373   # 1/255
  model-color-format=0          # RGB
  interval=0                    # set to 3 in Step 4 (Path A)
  parse-bbox-func-name=NvDsInferParseEfficientNMS
  custom-lib-path=/workspace/build_ds/libnvds_efficient_nms_parser.so
  [class-attrs-all]
  pre-cluster-threshold=0.1     # keep low boxes for ByteTrack Stage 2
  ```
* **Custom parser & pad probe patterns:**
  ```cpp
  // src/deepstream/nvdsparsebbox_efficient_nms.cpp
  extern "C" bool NvDsInferParseEfficientNMS(
      std::vector<NvDsInferLayerInfo> const& outputLayersInfo,
      NvDsInferNetworkInfo const& networkInfo,
      NvDsInferParseDetectionParams const& detectionParams,
      std::vector<NvDsInferObjectDetectionInfo>& objectList);
  CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseEfficientNMS);

  // Pad probe on PGIE src pad
  static GstPadProbeReturn pgie_src_probe(GstPad*, GstPadProbeInfo* info, gpointer user) {
    auto* batch = gst_buffer_get_nvds_batch_meta(GST_PAD_PROBE_INFO_BUFFER(info));
    for (NvDsMetaList* lf = batch->frame_meta_list; lf; lf = lf->next) {
      auto* fm = static_cast<NvDsFrameMeta*>(lf->data);
      // fm->source_id, fm->frame_num, fm->buf_pts (ns), fm->ntp_timestamp, fm->bInferDone
      for (NvDsMetaList* lo = fm->obj_meta_list; lo; lo = lo->next) {
        auto* om = static_cast<NvDsObjectMeta*>(lo->data);
        // om->rect_params.{left,top,width,height} (tlwh, mux res), om->confidence, om->class_id
      }
    }
    return GST_PAD_PROBE_OK;
  }
  ```
* **Small Details & Gotchas:**
  * **Look up output layers by `layerName`** (`num_detections`, `detection_boxes`, `detection_scores`, `detection_classes`), not index. Convert `xyxy` → `tlwh` in network input coords (640×640), clamp to `[0, 640]`, and drop degenerate (`w <= 0 || h <= 0`) boxes.
  * Set `nvstreammux` to `1920×1080`, `live-source=1`, and `batched-push-timeout` ≈ `1e6 / fps` µs (`33333` @ 30 FPS, `8333` @ 120 FPS). DeepStream pads letterboxes with **black (0)** vs. Phase 1's **gray (114)**—expect minor box differences. Delete `model-engine-file` whenever the ONNX changes.
  * **`fm->source_id`** comes from mux sink pad index (`sink_0`, `sink_1`, ...)—map `source_id → camera_name` explicitly. Use **`fm->bInferDone`** to detect skipped frames when `interval > 0`.
  * Metadata pointers are **valid only inside the probe**—copy data out. Inject objects via `nvds_acquire_obj_meta_from_pool()` + `nvds_add_obj_meta_to_frame()`, and allocate OSD strings with **`g_strdup`**.
  * Handle `GST_MESSAGE_ERROR`, `GST_MESSAGE_EOS`, and per-stream **`GST_NVEVENT_STREAM_EOS`** so one dead camera doesn't crash the app. Add a sliding-window PTS `fps_meter.hpp`.
  * **Optional Step 2b (host non-DeepStream path):** `rtspsrc ! rtph265depay ! h265parse ! nvh265dec ! "video/x-raw(memory:CUDAMemory),format=NV12" ! appsink` → extract device pointer from `GstCudaMemory` (ensure GStreamer uses the primary CUDA context) and call your Step 0 NV12 kernel + Phase 1 engine.
* **Done When:** `deepstream-app` renders a 2×2 tiled view with valid boxes (`enable-perf-measurement=1`), and your C++ `multicam_app` prints `cam_id, frame_num, pts_ms, num_objects` with stable FPS and survives killing one camera's ffmpeg stream.
* **Target Files:** `configs/deepstream/app_4cam.txt`, `configs/deepstream/pgie_yolov8n.txt`, `src/deepstream/nvdsparsebbox_efficient_nms.cpp`, `apps/multicam_app.cpp`, `include/video/ds_pipeline.hpp`, `include/video/ds_meta_utils.hpp`, `include/video/fps_meter.hpp`

---

### Step 3: 8-D Kalman Filter (Theory + Eigen C++) & Mahalanobis Chi-Square Gating
* **Track / Time:** B • ~5.5 h
* **Objective & Connection:** Derive the linear Kalman filter from first principles, implement allocation-free `KalmanFilterXYAH` and `KalmanFilterXYWH` + `box_utils.hpp` converters in C++/Eigen, and add uncertainty-aware Mahalanobis χ² gating. This is the motion backbone for Path A skipped frames (Step 4), ByteTrack/BoT-SORT (Steps 5–6), and Re-ID fusion (Step 9).
* **Core Math:**
  * **Predict:** $\hat{x}^- = F\hat{x},\quad P^- = F P F^\top + Q$
  * **Update:** $y = z - H\hat{x}^-,\quad S = H P^- H^\top + R,\quad K = P^- H^\top S^{-1},\quad \hat{x} = \hat{x}^- + K y,\quad P = (I - K H) P^-$
  * **Constant velocity ($dt = 1$ frame):** $F = \begin{bmatrix} I_4 & dt\,I_4 \\ 0 & I_4 \end{bmatrix},\quad H = \begin{bmatrix} I_4 & 0 \end{bmatrix}$
  * **Two 8-D states:** DeepSORT/ByteTrack uses $[u, v, \gamma, h, \dot u, \dot v, \dot\gamma, \dot h]$ ($\gamma = w/h$); **BoT-SORT** uses $[x_c, y_c, w, h, \dot x_c, \dot y_c, \dot w, \dot h]$ (direct width gives tighter boxes).
  * **Scale-aware noise ($\sigma_p = 1/20,\ \sigma_v = 1/160$, `xyah` form):**
    * Initial $P$: $\text{diag}([2\sigma_p h,\ 2\sigma_p h,\ 10^{-2},\ 2\sigma_p h,\ 10\sigma_v h,\ 10\sigma_v h,\ 10^{-5},\ 10\sigma_v h])^2$
    * $Q$: $\text{diag}([\sigma_p h,\ \sigma_p h,\ 10^{-2},\ \sigma_p h,\ \sigma_v h,\ \sigma_v h,\ 10^{-5},\ \sigma_v h])^2$, $\quad R$: $\text{diag}([\sigma_p h,\ \sigma_p h,\ 10^{-1},\ \sigma_p h])^2$
  * **Mahalanobis gating:** $d^2 = y^\top S^{-1} y$ computed via $L = \text{chol}(S)$, solve $L z = y$, then $d^2 = z^\top z$.
  * **χ² 95% thresholds (DOF → value):** 1: `3.8415`, **2: `5.9915`** (`only_position=true`), 3: `7.8147`, **4: `9.4877`** (full box), 5: `11.070`, 6: `12.592`, 7: `14.067`, 8: `15.507`, 9: `16.919`.
* **Small Details & Gotchas:**
  * **Fixed-size Eigen types only** (`Eigen::Matrix<float, 8, 8>`, `<8, 1>`, `<4, 4>`)—stack-allocated, SIMD-unrolled, zero heap allocations (at 50 tracks × 10 cams × 120 FPS = 60,000 predicts/s).
  * **Never call `.inverse()` on $S$.** Use Cholesky: `K = S.llt().solve(H * P).transpose()`. Re-symmetrize if needed: `P = 0.5f * (P + P.transpose())`.
  * In C++17/20, you do **not** need `EIGEN_MAKE_ALIGNED_OPERATOR_NEW`.
  * **FPS & Path A scaling:** defaults target ~30 FPS (MOT17); retune $\sigma$ smaller for 120 FPS. Call `predict()` **every frame** (letting $P$ grow and automatically widen gates on skipped frames) and `update()` **only when `bInferDone == true`** and matched.
  * Set gated cost entries to a **large finite number (`1e5`), never `INFINITY`** (avoids `inf - inf = NaN` in LAP solvers).
  * Verify `box_utils.hpp` (`xyxy↔tlwh↔xyah↔xywh_center`) with round-trip tests (`1e-5`) and run C++ unit tests under `-fsanitize=address,undefined`.
  * **Parity check:** compare 20 steps against Python Ultralytics/BoT-SORT `KalmanFilterXYAH` within `1e-4` (reference only—note Ultralytics is AGPL-3.0).
* **Done When:** You can derive $K$ on paper, GoogleTest passes parity + round-trip + 2/4-DOF gating tests (3σ passes, 5σ gated), and `predict+update` benchmarks **< 1 µs/track**.
* **Target Files:** `docs/notes/kalman_derivation.md`, `include/tracking/box_utils.hpp`, `include/tracking/kalman_filter.hpp`, `src/tracking/kalman_filter.cpp`, `tests/test_kalman.cpp`

---

### Step 4 (Weekend): Kalman-Predicted Boxes on Skipped Frames — The Path A Preview
* **Track / Time:** W • ~3 h
* **Objective & Connection:** Set `interval=3` in PGIE (infer 1 of every 4 batches). Inside the probe, maintain a simple per-camera Kalman track list (greedy IoU matching for now) and inject predicted boxes as `NvDsObjectMeta` whenever `bInferDone == false`. Proves the 4× GPU savings of Path A; the greedy matcher is swapped for ByteTrack/BoT-SORT in Steps 5–7 while the injection code remains.
* **Small Details & Gotchas:**
  * Tag injected boxes (e.g., `om->unique_component_id = 99` or a distinct color) to visually distinguish predicted vs. detected boxes.
  * Keep `pre-cluster-threshold=0.1`, but only spawn new tracks from detections `≥ 0.5` to prevent ghost tracks.
* **Done When:** Side-by-side recording of `interval=0` vs. `interval=3` shows smooth boxes on every frame, with PGIE GPU time and SM utilization (`nvidia-smi dmon -s u`) logged for both.
* **Target Files:** `apps/multicam_app.cpp`, `include/video/ds_meta_utils.hpp`

---

## WEEK 6 — Two-Stage Matching, CMC & BoT-SORT

---

### Step 5: Vendored `lapjv` Matching & ByteTrack Two-Stage Association
* **Track / Time:** A+B • ~4 h
* **Objective & Connection:** Vendor a battle-tested C++ Jonker-Volgenant (`lapjv`) solver (from `ByteTrack` or `gatagat/lap` under `third_party/lapjv/`) instead of writing it from scratch, wrap it in `linear_assignment(cost, thresh)` + IoU helpers, and implement `STrack` and `BYTETracker::update(detections)` with full two-stage association. BoT-SORT (Step 6) extends this directly, and `linear_assignment` is reused for cross-camera ID matching (Step 11).
* **Core Matching & Lifecycle Logic:**
  * **Rectangular → square padding:** pad `N×M` cost matrix to `(N+M)×(N+M)` with dummy entries at `cost_limit/2` so pairs above `cost_limit` stay unmatched (`lap.lapjv(..., extend_cost=True, cost_limit=thresh)` semantics).
  * **ByteTrack per-frame order (memorize):**
    1. Split detections into **high** (`score ≥ track_high_thresh`) and **low** (`track_low_thresh ≤ score < high`).
    2. Pool = tracked + lost tracks → run `multi_predict()`.
    3. **Stage 1:** high dets ↔ pool, IoU cost (optional `fuse_score`: `1 − IoU·score`), `match_thresh = 0.8`.
    4. **Stage 2:** low dets ↔ *remaining tracked (not lost)* tracks, IoU only, thresh `0.5`.
    5. Unmatched tracked → **Lost**.
    6. **Stage 3:** unconfirmed (new, seen once) tracks ↔ remaining high dets, thresh `0.7`; unmatched unconfirmed → **Removed**.
    7. Remaining high dets with `score ≥ new_track_thresh` → new tracks.
    8. Evict lost tracks older than `max_time_lost`; deduplicate tracked/lost pairs with IoU > `0.85` (keep older).
* **Small Details & Gotchas:**
  * **Handle `N == 0` or `M == 0` first** in `linear_assignment` (#1 tracker crash). Reuse `Eigen::MatrixXf` buffers to avoid per-frame allocations. Write `ious(tracks_xyxy, dets_xyxy)` in float **without the legacy `+1` pixel convention** and with an `eps` guard on union.
  * **Starting params:** paper (YOLOX-X) uses high `0.6`, low `0.1`, new `0.7`, match `0.8`, buffer `30`. For **YOLOv8n COCO**, start at high `0.5`, new `0.6` and tune.
  * **FPS scaling:** `max_time_lost = track_buffer × fps / 30` (at 120 FPS, `30` → **120 frames** = 1 s).
  * Maintain separate `local_id` (here) and `global_id` (Step 11), one `BYTETracker` per camera (no shared mutable state), and emit **confirmed tracks only** to avoid OSD flicker.
* **Done When:** Randomized tests up to 7×7 match brute-force permutations, a 100×100 solve takes **< 0.2 ms** (Release), unit tests cover every `STrack` state transition, and offline MOT17-02 shows stable IDs.
* **Target Files:** `third_party/lapjv/`, `include/tracking/matching.hpp`, `include/tracking/strack.hpp`, `include/tracking/byte_tracker.hpp`, `src/tracking/byte_tracker.cpp`, `configs/tracker.yaml`, `tests/test_lapjv.cpp`

---

### Step 6: Camera Motion Compensation (CMC) & BoT-SORT Assembly
* **Track / Time:** B • ~3.5 h
* **Objective & Connection:** Implement sparse optical-flow `GMC::apply(frame_gray) → 2×3 affine`, warp every track's Kalman mean and covariance before association, and assemble `BoTSORT` (switching to `KalmanFilterXYWH`, calling `GMC` before Stage 1, and exposing an `appearance_cost()` hook filled in Step 9).
* **Core Algorithm:**
  1. Downscale grayscale frame (`×0.5`).
  2. `goodFeaturesToTrack` on previous frame (masking out detected object boxes to track *background* only).
  3. `calcOpticalFlowPyrLK` (prev → cur) → `estimateAffinePartial2D(..., RANSAC)` → $A = [M \mid t]$ (rotation + uniform scale + translation).
  4. Rescale translation back to full resolution.
  5. **Warp `xywh` Kalman state:** $R_8 = I_4 \otimes M$, then $\text{mean} \leftarrow R_8\,\text{mean}$, $\text{mean}_{0:2} \mathrel{+}= t$, and $P \leftarrow R_8 P R_8^\top$.
* **Small Details & Gotchas:**
  * **Make CMC configurable per camera** (`cmc_enabled: false` by default for static CCTV; enable for PTZ/moving/vibrating feeds). Return **identity** if RANSAC finds too few inliers.
  * In DeepStream, map **downscaled** NVMM surfaces only (`NvBufSurfaceMap` + `NvBufSurfaceSyncForCpu` or a tiny CUDA downscale kernel). Debian's `libopencv-dev` has no CUDA optical flow; CPU at `×0.5` is fast enough for 1–4 moving feeds.
  * Keep ByteTrack and BoT-SORT selectable via `tracker: bytetrack|botsort` in `tracker.yaml`. Paper thresholds for Step 9: `proximity_thresh=0.5`, `appearance_thresh=0.25`.
* **Done When:** Debug video on MOT17-13 (moving camera) shows warped predicted boxes sticking to people during pans, and `BoTSORT` compiles with runtime tracker selection ready for evaluation.
* **Target Files:** `include/tracking/gmc.hpp`, `src/tracking/gmc.cpp`, `include/tracking/bot_sort.hpp`, `src/tracking/bot_sort.cpp`

---

### Step 7 (Weekend): Offline MOT17 Evaluation Harness (TrackEval) & Live BoT-SORT in DeepStream
* **Track / Time:** A+W • ~6 h
* **Objective & Connection:** Build `mot_eval_runner` to benchmark ByteTrack vs. BoT-SORT (HOTA, IDF1, MOTA, IDSW) on MOT17 train via **TrackEval**, then deploy `std::unordered_map<source_id, BoTSORT>` live inside your DeepStream probe (replacing Step 4's greedy matcher) and compare against NVIDIA's `nvtracker`.
* **Core Setup:**
  * **Offline runner:** reuse Phase 1's `DoubleBufferedPipeline` with `cv::imread` on MOT17 sequences, writing `frame,id,x,y,w,h,conf,-1,-1,-1` (**1-based frame**, **tlwh** in original pixels).
  * **Live probe:** write `om->object_id = local_id` on detected objects, inject predicted boxes on skipped frames, and wrap tracker update in an NVTX range (`nvtxRangePushA("botsort")`) for Step 15 profiling.
* **Small Details & Gotchas:**
  * **MOT17:** read `seqinfo.ini` (`frameRate` varies: 14/25/30 FPS) to scale `max_time_lost`; filter to **class `0` (person)** only; use **relative comparisons** (COCO YOLOv8n scores lower than MOT17-trained detectors). Moving sequences (**MOT17-05, -10, -11, -13**) verify CMC gains. MOT17 is CC BY-NC-SA (benchmark only, don't ship).
  * **Live DeepStream:** convert `rect_params` ↔ tracker format in one place only. Benchmark NVIDIA's `nvtracker` (NvDCF / NvSORT) on the same streams as a reference. *(Stretch: implement NVIDIA's low-level NvMOT `ll-lib-file` API after the probe works.)*
* **Done When:** `scripts/eval/run_trackeval.sh` records HOTA/IDF1/MOTA/IDSW showing BoT-SORT (CMC on) ≥ ByteTrack on moving sequences; 4 live cameras run with stable IDs at `interval=3`, tracker time **< 0.5 ms/frame/camera** (~50 objects), with a short comparison vs. `nvtracker`.
* **Target Files:** `apps/mot_eval_runner.cpp`, `scripts/eval/run_trackeval.sh`, `apps/multicam_app.cpp`, `artifacts/docs/phase2_results/tracking_metrics.md`

---

## WEEK 7 — Metric Learning Embeddings vs. Vector Similarity Search

---

### Step 8: Metric Learning Theory, OSNet Training/Fine-Tuning & Dynamic ONNX Export
* **Track / Time:** B • ~4.5 h (+ GPU training)
* **Objective & Connection:** Master Re-ID metric learning losses/metrics, obtain a compact `osnet_x1_0` (2.2M) or `osnet_x0_25` (~0.2M) model (pretrained or fine-tuned on Market-1501), and export a dynamic-batch ONNX model for Step 9's secondary TensorRT engine.
* **Core Concepts & Specs:**
  * **Embeddings & Losses:** L2-normalized 512-D vectors → cosine similarity $= f_a \cdot f_b$, distance $= 1 - f_a \cdot f_b$. **Triplet loss** $\mathcal{L} = \max(0, d(a,p) - d(a,n) + m)$ ($m \approx 0.3$) with **batch-hard mining** + **PK sampling** (16 IDs × 4 imgs = 64). **ArcFace** adds angular margin $m \approx 0.5$, scale $s \approx 30$. **"Bag of Tricks" (Luo et al.):** ID loss + triplet + **BNNeck** (BN between triplet features and classifier) + label smoothing + warmup.
  * **Metrics:** **Rank-1** and **mAP** evaluated across *different* cameras only.
  * **Model & Datasets:** Input **256×128 (H×W)** RGB, **ImageNet norm** (`mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`), output **512-D**. Market-1501 = 1,501 IDs / 6 cams (train 751 IDs, test 750 IDs). Vehicle equivalent: **VeRi-776**.
* **Small Details & Gotchas:**
  * **Domain shift** (outdoor Market-1501 → indoor client camera) is the #1 Re-ID failure—OSNet-AIN or fine-tuning on ~50 client IDs helps hugely.
  * Use your `football` conda env (install `torchreid` from GitHub source if PyPI lags). On 6 GB VRAM, `osnet_x1_0` batch 64 + AMP (FP16) fits—monitor `nvidia-smi`.
  * **Export in `eval()` mode** (train mode returns logits + batch stats), opset 17, `dynamic_axes={"input": {0: "N"}, "embedding": {0: "N"}}`. Pick and document **one** place to L2-normalize (in ONNX or C++).
  * **Parity:** across 20 crops, ONNX Runtime vs. PyTorch cosine similarity **> 0.999** (and FP16 TRT **> 0.995** in Step 9).
* **Done When:** You can explain batch-hard mining and BNNeck; `artifacts/onnx_files/osnet_x1_0_dyn.onnx` passes parity checks with Rank-1/mAP recorded.
* **Target Files:** `docs/notes/metric_learning.md`, `scripts/reid/train_osnet.py`, `scripts/reid/export_osnet_onnx.py`, `scripts/reid/verify_onnx_parity.py`

---

### Step 9: Re-ID TensorRT/SGIE, GPU Crop Kernel, Quality Gating & Appearance Fusion
* **Track / Time:** A+B • ~4.5 h
* **Objective & Connection:** Run OSNet zero-copy on GPU crops via DeepStream SGIE (and a batched CUDA ROI crop kernel for the custom path), enforce quality-gated embedding extraction + EMA smoothing, and fill `BoTSORT::appearance_cost()`. Clean per-track embeddings feed the Global ID gallery (Steps 10–11).
* **SGIE config (`configs/deepstream/sgie_osnet.txt`):**
  ```ini
  [property]
  onnx-file=/workspace/artifacts/onnx_files/osnet_x1_0_dyn.onnx
  batch-size=32                 # max crops per batch
  network-mode=2
  process-mode=2                # secondary (operates on PGIE objects)
  gie-unique-id=2
  operate-on-gie-id=1
  operate-on-class-ids=0        # persons only
  network-type=100              # raw tensor output
  output-tensor-meta=1          # attach NvDsInferTensorMeta
  net-scale-factor=0.0173520    # ≈ 1/(255*0.226) -- prefer baked ONNX norm below
  offsets=123.675;116.28;103.53
  model-color-format=0
  input-object-min-width=32
  input-object-min-height=64
  ```
* **Quality Gating, EMA & BoT-SORT Fusion Rules:**
  * **Extract only if:** confirmed track, box `≥ 32×64 px`, score `≥ 0.6`, max IoU with other boxes `< 0.3` (not occluded), not touching frame border, and every Nth inferred frame (e.g., 5; also use `secondary-reinfer-interval`).
  * **EMA update:** $f_t = \alpha f_{t-1} + (1 - \alpha) f_{new}$ ($\alpha = 0.9$), then **re-normalize** $f_t$.
  * **BoT-SORT fusion (Stage 1 high-conf only; Stage 2 stays IoU-only):** $d^{emb} = 1 - \cos$; set $d^{emb} = 1$ if $d^{emb} > \theta_{emb} = 0.25$ **or** $d^{IoU} > \theta_{IoU} = 0.5$; final cost $= \min(d^{IoU}, d^{emb})$.
* **Small Details & Gotchas:**
  * **`nvinfer` supports only ONE `net-scale-factor` across all RGB channels**, whereas ImageNet std differs per channel. **Prefer baking exact per-channel Sub/Div nodes into the ONNX graph** (`bake_imagenet_norm.py`) and feeding plain `/255` input.
  * Read raw embeddings from `NvDsInferTensorMeta` (`NVDSINFER_TENSOR_OUTPUT_META`) in `obj_user_meta_list` (`out_buf_ptrs_host[0]`).
  * Custom-path kernel: `launch_roi_crop_kernel(nv12_ptr, pitch, W, H, d_boxes[N], N, dst[N,3,256,128], norm)` with **one thread block row per crop**, max N=64, profile `min=1, opt=16, max=64`.
* **Done When:** Every confirmed person has a 512-D L2-normalized embedding in the probe within frame budget, and TrackEval records the IDF1 delta with appearance fusion on vs. off.
* **Target Files:** `configs/deepstream/sgie_osnet.txt`, `scripts/reid/bake_imagenet_norm.py`, `src/preprocess/roi_crop_kernel.cu`, `include/preprocess/roi_crop_kernel.cuh`, `include/reid/embedding_bank.hpp`, `src/tracking/bot_sort.cpp`

---

### Step 10: Vector Similarity Search — Eigen Ring-Buffer Gallery vs. FAISS
* **Track / Time:** A • ~3 h
* **Objective & Connection:** Build a `Gallery` interface with two backends—(1) Eigen brute-force cosine search (`G[N×512] · q`) and (2) FAISS `IndexIDMap2(IndexFlatIP)`—and benchmark both at 1k, 10k, and 100k vectors. This serves as the storage layer for Step 11's Global ID Manager and tells you exactly when a vector index pays off.
* **Small Details & Gotchas:**
  * **Below ~10k vectors, a BLAS-backed Eigen matrix-vector product takes microseconds on CPU**—GPU FAISS is overkill for a single site; measure first.
  * `IndexFlatIP` computes exact inner product = cosine similarity **only on L2-normalized float32 vectors** (forgetting to normalize silently breaks rankings).
  * Wrap in **`IndexIDMap2`** so vector IDs map directly to `global_id` and `remove_ids` supports **TTL eviction** (5–15 min) to bound memory and prevent stale matches.
  * Store **K diverse samples per ID** (e.g., 10 views: front/back/side) rather than one EMA vector; score via max or top-3 mean similarity.
  * C++ FAISS install: `conda install -c pytorch faiss-cpu` (includes headers + `libfaiss.so`), `apt-cache search faiss`, or build via CMake.
* **Done When:** Benchmark table (backend × gallery size → µs/query, top-5) is recorded and `test_gallery.cpp` passes add/search/remove/TTL tests.
* **Target Files:** `include/reid/gallery.hpp`, `src/reid/gallery_eigen.cpp`, `src/reid/gallery_faiss.cpp`, `tests/test_gallery.cpp`

---

### Step 11 (Weekend): Cross-Camera Global ID Manager & Cam1 → Cam2 Hand-Off Demo
* **Track / Time:** W • ~3 h (+ filming)
* **Objective & Connection:** Build `GlobalIdManager` to match newly appearing tracks against a **lost-track pool** using appearance + spatio-temporal topology constraints, then film 2–4 non-overlapping camera clips and validate live Cam1 → Cam2 ID hand-off end-to-end. Week 8's analytics and final demo build directly on this `global_id` and footage.
* **Core Matching Rules:**
  * **Camera topology graph:** e.g., `cam1 → cam2` with valid transit window `[3 s, 60 s]` filters out impossible matches cheaply.
  * **Deferred assignment:** wait for **3–5 quality embeddings**, average them, then decide: `≥ 0.65` → inherit `global_id`; `0.5–0.65` → defer; `< 0.5` after N samples → assign new `global_id` (calibrate on your footage).
  * **One-to-one assignment:** resolve competing new tracks with your Step 5 `lapjv` wrapper—never assign one `global_id` to two simultaneous tracks in non-overlapping cameras.
* **Small Details & Gotchas:**
  * Run `GlobalIdManager` on a dedicated worker thread via queue (preferred, Rule 2) or guard with a mutex.
  * Use **`ntp_timestamp` / `attach-sys-ts=1`** for cross-camera timing (never per-stream PTS, which starts at 0 per camera). Log every merge (`new_local → global, similarity, Δt`) for debugging.
  * **Demo filming:** re-encode phone clips to constant frame rate (`-vsync cfr -r 30`—phone VFR breaks timing), run one clothing-change test to observe Re-ID limits, and obtain consent before publishing faces.
* **Done When:** Unit tests cover inherit/new/deferred/topology-reject cases, and a split-screen demo video shows the same `global_id` transferring across cameras with a printed merge log.
* **Target Files:** `include/reid/global_id_manager.hpp`, `src/reid/global_id_manager.cpp`, `configs/camera_topology.yaml`, `tests/test_global_id.cpp`, `scripts/camera_farm/push_demo_clips.sh`

---

## WEEK 8 — Spatial Business Logic & Output Streaming

---

### Step 12: Spatial Analytics — Geometry, Event Engine (Zones/Lines/Dwell) & KDE Heatmaps
* **Track / Time:** B • ~6 h
* **Objective & Connection:** Implement computational geometry primitives (`geometry.hpp`), a debounced `EventEngine` emitting `zone_enter`, `zone_exit`, `line_cross`, and `dwell_exceeded` events, and a Gaussian **KDE Heatmap** generator. Outputs feed Step 13's WebSockets and OSD overlays (and Phase 3 floor-plan homography).
* **Core Math & Logic:**
  * **Foot point:** bottom-center $(x_c, y_2)$ (floor contact, not waist center).
  * **Point-in-polygon:** horizontal ray casting with half-open edge rule `(yi > py) != (yj > py)` (odd = inside).
  * **Line crossing:** cross product $\text{cross}(b-a, p-a) = (b_x-a_x)(p_y-a_y) - (b_y-a_y)(p_x-a_x)$ determines side & direction; intersect trajectory segment `(prev_foot → cur_foot)` with the line + per-`(global_id, line)` cooldown.
  * **KDE Heatmap:** $\hat{f}(x) = \frac{1}{n h^2}\sum_i K(\frac{x - x_i}{h})$ = accumulate foot points on a **1/8-res grid** (240×135 for 1080p) and apply separable `cv::GaussianBlur` ($\sigma = h$).
* **Small Details & Gotchas:**
  * **Image y-axis points down**—define `"in_direction"` explicitly in config with a reference image. Scale source-resolution polygons to mux resolution once on load.
  * **Debounce & hysteresis:** require **5 consecutive frames** inside before `zone_enter` and a **1 s grace period** outside before `zone_exit` to stop boundary flicker.
  * **Media time & `global_id`:** compute `dwell = exit_ts − enter_ts` from PTS/NTP (not `steady_clock`); key state by `global_id` (configurable per-camera vs. site-wide); hot-reload `configs/zones/cam*.json` via file `mtime`.
  * **Heatmaps:** apply live exponential decay (`grid *= 0.98` per sec) or daily cumulative reset; weight points by **`dt` (time)**, not frame count (so 120 FPS ≠ 4× hotter than 30 FPS); normalize by the **99th percentile** so one standing person doesn't saturate the colormap. Keep the grid decoupled for Phase 3 floor-plan coordinates.
* **Done When:** Geometry unit tests pass (convex/concave polygons, edge points, both line directions), replaying demo footage yields identical event counts across 3 runs, and a heatmap PNG + live overlay highlight true dwell hotspots.
* **Target Files:** `include/analytics/geometry.hpp`, `tests/test_geometry.cpp`, `include/analytics/event_engine.hpp`, `src/analytics/event_engine.cpp`, `configs/zones/cam1.json`, `include/analytics/heatmap.hpp`, `src/analytics/heatmap.cpp`

---

### Step 13: Outputs — WebSocket JSON Event Streaming & Annotated RTSP Output (OSD/NVENC)
* **Track / Time:** A • ~6 h
* **Objective & Connection:** Broadcast versioned JSON events over a non-blocking **Boost.Beast WebSocket** server, and build the DeepStream visual output tail (`nvmultistreamtiler → nvdsosd → nvv4l2h264enc → rtspclientsink`) streaming annotated video to `rtsp://localhost:8554/analytics`. Feeds the browser test dashboard, Phase 4 VLM agents, and Step 15's demo video.
* **Event JSON schema (`schema_version: "1.0"`):**
  ```json
  {
    "schema_version": "1.0", "event_type": "zone_enter", "event_id": "c1-000123",
    "timestamp_utc": "2026-12-14T07:23:51.120Z", "camera_id": "cam1", "zone_id": "loading_dock",
    "global_id": 42, "local_track_id": 7, "class": "person", "confidence": 0.83,
    "bbox_tlwh": [812, 404, 96, 230], "foot_point": [860, 634]
  }
  ```
* **RTSP output tail:**
  ```text
  ... ! nvmultistreamtiler rows=2 columns=2 width=1920 height=1080 ! nvvideoconvert ! nvdsosd !
      nvvideoconvert ! nvv4l2h264enc bitrate=6000000 iframeinterval=30 ! h264parse !
      rtspclientsink location=rtsp://localhost:8554/analytics protocols=tcp
  ```
* **Small Details & Gotchas:**
  * **Never do network I/O in the probe (Rule 2).** Push serialized `nlohmann::json` strings into a **bounded MPSC queue**; if full, **drop oldest + increment `dropped_events`** so video never stalls. Use ISO-8601 UTC millisecond timestamps. Boost.Beast is header-only (`libboost-dev`); verify with a ~50-line HTML/JS dashboard.
  * **GeForce NVENC session limits:** tile all cameras into **one** hardware-encoded stream rather than encoding N streams separately.
  * Draw zones/lines via `NvDsDisplayMeta` (`nvds_acquire_display_meta_from_pool`, max 16 primitives per meta—acquire more as needed) and dwell timers via `g_strdup_printf("ID %d | %.1fs", gid, dwell)`. Tune `iframeinterval` (e.g., 30) for fast viewer join.
  * **Optional Path A zero-decode recording:** `tee` compressed RTSP before the decoder → `h265parse ! splitmuxsink location=rec/cam1_%05d.mp4 max-size-time=60000000000` (60 s chunks in **ns**).
* **Done When:** Browser client displays live events from 4 cameras without slowing video even when the client disconnects/stalls; VLC/ffplay plays `rtsp://localhost:8554/analytics` with IDs, dwell timers, and zones while `nvidia-smi dmon -s u` shows active `enc` and `dec`.
* **Target Files:** `include/io/json_schema.hpp`, `include/io/event_publisher.hpp`, `src/io/websocket_server.cpp`, `tools/dashboard/index.html`, `include/video/ds_pipeline.hpp`, `src/video/osd_renderer.cpp`

---

### Step 14 (Weekend): Full System Integration (`multicam_app`)
* **Track / Time:** W • ~3 h
* **Objective & Connection:** Wire Detector → BoT-SORT → Re-ID SGIE → Global ID Manager → Event Engine/Heatmaps → WebSockets + Annotated RTSP into one unified executable launched by one config: `./build/multicam_app --config configs/site_demo.yaml`.
* **Small Details & Gotchas:**
  * Centralize cameras (URL, FPS, CMC flag), PGIE/SGIE paths, tracker params, topology, zones, and outputs in `site_demo.yaml` and **validate at startup** with clear errors.
  * **Graceful SIGINT shutdown:** send EOS → drain pipeline → flush event queue → close WebSockets → finalize recordings.
  * Print one summary line per second per camera: FPS, objects, active tracks, events/s, `dropped_events`.
* **Done When:** Full 4-camera system runs 30 minutes cleanly with zero crashes, flat memory (`/proc/<pid>/status` VmRSS), and no FPS decay.
* **Target Files:** `apps/multicam_app.cpp`, `configs/site_demo.yaml`

---

## WRAP-UP — Profiling, Scaling, Robustness & Deliverable

---

### Step 15: Profiling & Scaling (Path A), Robustness/Soak, Docker & Portfolio Deliverable
* **Track / Time:** A+W • ~8 h
* **Objective & Connection:** Benchmark 1 → 4 → 8 → 10 streams to pinpoint hardware bottlenecks, harden RTSP reconnects and memory safety, package a reproducible multi-stage Docker image, and ship the `multicam-reid-analytics-engine` portfolio deliverable.
* **Profiling commands:**
  ```bash
  nvidia-smi dmon -s u                          # sm, mem, enc, dec (%)
  nsys profile -t cuda,nvtx,osrt -o artifacts/profiles/ds_4cam ./build/multicam_app --config ...
  GST_TRACERS="latency(flags=pipeline+element)" GST_DEBUG=GST_TRACER:7 ./build/multicam_app ...
  ```
* **Scaling benchmark table (fill every cell + 1-paragraph bottleneck analysis per row):**

  | Streams | Codec / Res / FPS | PGIE `interval` | Batch | Per-Stream FPS | SM % | DEC % | ENC % | CPU % | Tracker ms | E2E Latency |
  | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
  | 1 | H.265 1080p30 | 0 | 1 | | | | | | | |
  | 4 | H.265 1080p30 | 0 | 4 | | | | | | | |
  | 4 | H.265 1080p120 | 3 | 4 | | | | | | | |
  | 8 | H.265 1080p60 | 3 | 8 | | | | | | | |
  | **10** | **H.265 1080p120 (Path A)** | **3** | **10** | | | | | | | |
  | 10 | H.264 1080p120 (control) | 3 | 10 | | | | | | | |

* **Small Details & Gotchas:**
  * **Glass-to-glass latency:** burn source timestamps via `ffmpeg drawtext=text='%{localtime\:%T.%3N}'` and compare against output wall clock. Check **DEC % first** (H.264 CABAC control reproduces Phase 1's NVDEC bottleneck), then SM %. Account for local ffmpeg farm CPU load.
  * **Robustness:** configure `nvurisrcbin` **`rtsp-reconnect-interval`** and **reset that camera's tracker + CMC state** on reconnect. Hunt leaks with ASan/UBSan (CPU tests), `compute-sanitizer` (`.cu` kernels), and VmRSS + `nvidia-smi` memory over a **2-hour soak** with 2 forced camera disconnects (Valgrind is unreliable with CUDA).
  * **Docker:** multi-stage build (same DeepStream base → slim runtime), `--gpus all`, volume-mount `configs/` + `artifacts/ds_engines/`, and **build TRT engines on first start** (GPU/TRT-version specific).
* **Deliverable requirements (README + 60 s demo):**
  1. Architecture diagram (Part I.2) + `docker run` quick start + config reference.
  2. **Tracking table:** ByteTrack vs. BoT-SORT vs. BoT-SORT+Re-ID on MOT17 train (HOTA/IDF1/MOTA/IDSW, Steps 7 & 9).
  3. **Re-ID table:** model, Rank-1, mAP, FP16 TRT ms per 32-crop batch (Steps 8–9) + Eigen vs. FAISS gallery table (Step 10).
  4. **Scaling table** (incl. Path A) + `nsys` timeline showing overlapping NVDEC, PGIE, SGIE, and tracker NVTX ranges.
  5. **60 s split-screen demo video:** person leaves Cam 1 → enters Cam 2 ~10 s later keeping **ID #42** + live dwell timer → WebSocket zone-enter event + KDE heatmap overlay.
* **Done When:** Scaling table + `nsys` screenshot complete; 2 h soak with 2 disconnects shows flat memory & clean auto-resume; fresh clone + `docker run` reproduces the demo with every README metric backed by `artifacts/docs/phase2_results/`.
* **Target Files:** `artifacts/docs/phase2_results/scaling_benchmark.md`, `artifacts/docs/phase2_results/robustness.md`, `docker/Dockerfile.deepstream`, `scripts/soak_test.sh`, `README.md`

---

## Part III — Quick Reference

### III.1 Step Dependency Map

```mermaid
flowchart TD
    S0["0 Fixes + Env"] --> S1["1 Cam Farm + GStreamer"] --> S2["2 DeepStream C++ + Parser"]
    S0 --> S3["3 KF Eigen + Gating"]
    S2 --> S4["4 interval=3 Preview"]
    S3 --> S4
    S3 --> S5["5 lapjv + ByteTrack"]
    S5 --> S6["6 CMC + BoT-SORT"]
    S4 --> S7["7 MOT17 + Live BoT-SORT"]
    S6 --> S7
    S8["8 Metric Learning + OSNet"] --> S9["9 Re-ID SGIE + EMA Fusion"]
    S6 --> S9
    S9 --> S11["11 Global IDs + Hand-Off"]
    S10["10 Eigen vs FAISS Gallery"] --> S11
    S11 --> S14["14 Full Integration"]
    S12["12 Geometry + Events + KDE"] --> S14
    S13["13 WebSocket + RTSP Out"] --> S14
    S14 --> S15["15 Scaling + Soak + Deliverable"]
```

### III.2 Parameter Cheat Sheet (Starting Values — Always Tune)

| Component | Parameter | Start Value | Note |
| :--- | :--- | :--- | :--- |
| EfficientNMS | `score_threshold` | `0.1` | Keep low boxes for ByteTrack Stage 2 |
| PGIE | `interval` | `0` → `3` | `3` = infer 1 of 4 batches (Path A) |
| nvstreammux | `batched-push-timeout` | `1e6 / fps` µs | 33333 @ 30 FPS, 8333 @ 120 FPS |
| Kalman | `σ_pos`, `σ_vel` | `1/20`, `1/160` | Tuned for ~30 FPS; retune at 120 FPS |
| Gating | χ² 95% (4 DOF / 2 DOF) | `9.4877` / `5.9915` | Gated cost = `1e5`, never `inf` |
| ByteTrack | high / low / new | `0.5` / `0.1` / `0.6` | Paper: `0.6 / 0.1 / 0.7` with YOLOX-X |
| ByteTrack | `match_thresh` | `0.8` | Stage 2 = `0.5`, unconfirmed = `0.7` |
| ByteTrack | `track_buffer` | `30` × fps/30 | = 1 s at any FPS |
| BoT-SORT | `proximity_thresh` / `appearance_thresh` | `0.5` / `0.25` | IoU + embedding fusion gates |
| Re-ID | EMA `α` | `0.9` | Re-normalize after every update |
| Global IDs | accept / defer | `≥ 0.65` / `0.5–0.65` | Calibrate on your footage |
| Events | enter debounce / exit grace | 5 frames / 1 s | Prevents boundary flicker |
| Heatmap | grid / live decay | 1/8 res / `0.98` per s | Weight by dt, not frames |

### III.3 Glossary of New Terms

| Term | Plain-English Meaning |
| :--- | :--- |
| **MOT** | Multi-Object Tracking: giving every object a consistent ID across frames. |
| **SORT / DeepSORT** | Simple Online and Realtime Tracking (Kalman + Hungarian on IoU). DeepSORT adds an appearance embedding. |
| **ByteTrack** | Tracker that also associates *low-confidence* detections in a second stage to survive occlusion. |
| **BoT-SORT** | "Bag of Tricks for SORT": ByteTrack + XYWH Kalman + Camera Motion Compensation + Re-ID fusion. |
| **Re-ID** | Re-Identification: recognizing the same person/vehicle again (across time or cameras) from appearance. |
| **CMC / GMC** | Camera / Global Motion Compensation: estimating and removing the camera's own movement. |
| **PGIE / SGIE** | Primary / Secondary GPU Inference Engine in DeepStream (detector on full frames / classifier or Re-ID on crops). |
| **NvDsBatchMeta** | DeepStream's metadata tree attached to each batched buffer: batch → frames → objects → user meta. |
| **NVMM** | NVIDIA's GPU-resident buffer memory type in DeepStream caps (zero-copy between plugins). |
| **NV12** | 4:2:0 YUV format output by NVDEC: full-res Y plane + half-res interleaved UV plane. |
| **HOTA / IDF1 / MOTA** | Tracking metrics: balanced detection + association / identity consistency / detection-centric accuracy. |
| **Rank-1 / mAP** | Re-ID metrics: top-1 match accuracy / mean average precision over the full ranking. |
| **KDE** | Kernel Density Estimation: smoothing point samples into a continuous density map (heatmap). |
| **Foot Point** | Bottom-center of a bounding box. The object's contact point with the floor, used for zone logic. |

### III.4 Phase 2 Completion Checklist

- [ ] **Step 0:** NMS re-grafted at 0.1, `max_batch` ≥ 10, NV12 kernel, DeepStream container running
- [ ] **Week 5 (Steps 1–4):** 4-cam DeepStream C++ app + Eigen KF (parity-tested) + `interval=3` prediction demo
- [ ] **Week 6 (Steps 5–7):** Vendored `lapjv` + ByteTrack + CMC + BoT-SORT, MOT17 metrics table, live tracker in probe
- [ ] **Week 7 (Steps 8–11):** OSNet ONNX/TRT, SGIE embeddings, EMA fusion, Eigen vs. FAISS benchmark, Cam1 → Cam2 hand-off demo
- [ ] **Week 8 (Steps 12–14):** Geometry + event engine + KDE heatmaps + WebSocket JSON + annotated RTSP output + full integration
- [ ] **Wrap-up (Step 15):** Scaling table (incl. Path A 10 × 1080p120), 2 h soak, Docker image, README + 60 s demo
