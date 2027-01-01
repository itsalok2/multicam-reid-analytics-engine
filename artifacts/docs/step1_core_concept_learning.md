# Step 1 — Core Concepts Learning Guide
## Video Bitstreams, RTSP Streaming, NV12, and GStreamer

This guide covers all theoretical foundations required for **Step 1 (Video Streaming Fundamentals, Synthetic Camera Farm & GStreamer Basics)**. Every concept is explained in plain, direct technical terms (no analogies) and tied directly to the commands you will run.

---

## 1. Video Compression & Bitstreams (H.264 / H.265)

Raw uncompressed video is too large to transmit over a network or store at high frame rates:
* 1080p RGB (3 bytes/px) at 30 FPS: `1920 × 1080 × 3 × 30 ≈ 186.6 MB/s` (~1.49 Gbps).
* 1080p NV12 (1.5 bytes/px) at 30 FPS: `1920 × 1080 × 1.5 × 30 ≈ 93.3 MB/s` (~746 Mbps).

Video codecs (**H.264 / AVC** and **H.265 / HEVC**) compress this by exploiting two types of redundancy:
1. **Spatial redundancy:** neighboring pixels within a single frame are similar.
2. **Temporal redundancy:** consecutive frames in a video are mostly identical except for moving objects.

### 1.1 Frame Types: I, P, and B Frames
A compressed bitstream contains three types of frames:
* **I-frame (Intra-coded / Keyframe):** Encoded completely on its own using only spatial compression. Does not depend on any other frame. Largest in bytes, but required to start decoding.
* **P-frame (Predicted):** Stores only the difference (motion vectors + residual) relative to a **previous** decoded frame. Much smaller than an I-frame.
* **B-frame (Bi-directionally predicted):** Stores differences relative to **both past and future** frames. Highest compression ratio, but introduces reordering and latency.

### 1.2 Decode Order (DTS) vs. Display Order (PTS)
Every encoded frame carries two timestamps:
* **DTS (Decoding Timestamp):** The time at which the decoder must decode the frame.
* **PTS (Presentation Timestamp):** The time at which the frame must be displayed or processed by downstream logic (such as a tracker).

**Case A — Without B-frames (`-bf 0`, I and P frames only):**
* Sequence: `Frame 0 (I) → Frame 1 (P, refs 0) → Frame 2 (P, refs 1)`
* **Decode order (DTS):** `0, 1, 2`
* **Display order (PTS):** `0, 1, 2`
* Here **`DTS == PTS`**. Each frame is decoded and emitted immediately in chronological order.

**Case B — With B-frames (e.g., I, B, B, P):**
* Chronological display order: `Frame 0 (I) → Frame 1 (B) → Frame 2 (B) → Frame 3 (P)`
* Frames 1 and 2 depend on both Frame 0 (past) and Frame 3 (future).
* Therefore, the decoder **must decode Frame 3 before Frames 1 and 2**:
  * **Decode order (DTS):** `0, 3, 1, 2`
  * **Display order (PTS):** `0, 1, 2, 3`

**Step-by-step inside the decoder (`0 (I) → 1 (B) → 2 (B) → 3 (P)`):**

| Step | Arrives to be decoded (**DTS / Decode Order**) | What the decoder does | Shown on screen (**PTS / Display Order**) |
| :--- | :--- | :--- | :--- |
| 1 | **Frame 0 (I)** | Decodes immediately (complete standalone frame) | **1st** (`t = 0`) |
| 2 | **Frame 3 (P)** | Decodes using Frame 0, holds it in memory | **4th** (`t = 3`) |
| 3 | **Frame 1 (B)** | Decodes using Frame 0 + Frame 3 | **2nd** (`t = 1`) |
| 4 | **Frame 2 (B)** | Decodes using Frame 0 + Frame 3 | **3rd** (`t = 2`) |

The network/file order is `0, 3, 1, 2`, while the screen order is `0, 1, 2, 3`. The decoder holds Frame 3 in a buffer until Frames 1 and 2 are decoded, then outputs all four in `0, 1, 2, 3` order.

**Why we always set `-bf 0` for live AI pipelines:**
1. **Zero reordering latency:** The decoder never has to wait and buffer extra frames for a future reference frame.
2. **Monotonic timestamps:** Frames exit the decoder in strictly increasing PTS order, preventing out-of-order jumps in Kalman filter prediction and dwell-time calculations.

### 1.3 GOP (Group of Pictures)
* **Definition:** The repeating sequence of frames from one I-frame up to (but not including) the next I-frame.
* **Parameter (`-g` in ffmpeg):** GOP length in frames.
  * Example: `-g 30` at 30 FPS (or `-g 120` at 120 FPS) places **1 keyframe every 1 second**.
* **Trade-off:**
  * Shorter GOP → faster stream join / recovery after a dropped connection, slightly higher bitrate.
  * Longer GOP → lower bitrate, but a newly connected client must wait longer (up to one full GOP duration) before the first clean frame appears.

### 1.4 NAL Units & Parameter Sets (VPS / SPS / PPS)
* **NAL Unit (Network Abstraction Layer Unit):** The elementary byte packet of an H.264/H.265 bitstream. Every frame slice and every header is packaged as one or more NAL units.
* **Parameter Sets (Bitstream Headers):**
  * **VPS (Video Parameter Set — H.265 only):** High-level stream/layer info.
  * **SPS (Sequence Parameter Set):** Resolution, color format (4:2:0), profile, level, frame rate info.
  * **PPS (Picture Parameter Set):** Quantization and entropy coding parameters.
* **Critical rule:** A hardware decoder (NVDEC) **cannot decode any frame** until it receives valid VPS/SPS/PPS headers followed by an I-frame. In live RTSP streams, these headers are sent in the SDP and/or repeated before every keyframe.

### 1.5 H.264 vs. H.265 (HEVC) for Multi-Camera NVDEC
* **H.265** achieves roughly 35–50% lower bitrate than H.264 at equal visual quality, and its parallelized decoding architecture scales significantly better on NVIDIA NVDEC than H.264's sequential CABAC entropy decoding.
* That is why our Phase 2 multi-camera pipeline defaults to **H.265 (`hevc_nvenc` / `hevc_cuvid` / `nvh265dec`)** and uses H.264 only as a benchmark control in Step 15.

---

## 2. Network Video Streaming (RTSP Stack)

IP cameras and MediaMTX do not send raw `.mp4` files; they stream live packets using four cooperating protocols:

| Protocol | Full Name | Role |
| :--- | :--- | :--- |
| **RTSP** | Real-Time Streaming Protocol | Control session (`DESCRIBE`, `SETUP`, `PLAY`, `PAUSE`, `TEARDOWN`). Carries commands, **not** video pixels. |
| **SDP** | Session Description Protocol | Text metadata returned by `DESCRIBE`. Lists codec (H.265), RTP payload type, clock rate (typically 90 kHz), and VPS/SPS/PPS headers. |
| **RTP** | Real-time Transport Protocol | Carries the actual compressed video NAL units, each tagged with a sequence number and RTP timestamp. |
| **RTCP** | RTP Control Protocol | Side-channel carrying **Sender Reports (SR)** that map RTP timestamps to real wall-clock **NTP timestamps**—essential for synchronizing multiple cameras in cross-camera Re-ID. |

### 2.1 Handshake Sequence
1. Client sends `DESCRIBE rtsp://localhost:8554/cam1` → Server replies with **SDP**.
2. Client sends `SETUP` → negotiates transport (**TCP interleaved** vs. **UDP** ports).
3. Client sends `PLAY` → Server begins sending **RTP** (video) + **RTCP** (timing).
4. Client sends `TEARDOWN` → cleanly closes the session.

### 2.2 Why TCP (`-rtsp_transport tcp`) on Localhost
* **UDP** has lower theoretical overhead, but under bursty local CPU/loopback load, kernel socket buffers drop packets → missing NAL units → smeared/corrupted decoded frames.
* **TCP** guarantees ordered, lossless packet delivery over localhost with negligible overhead. Always pass `-rtsp_transport tcp` in `ffmpeg` and `protocols=tcp` in GStreamer `rtspsrc`.

### 2.3 Key `ffmpeg` Flags for the Synthetic Camera Farm
* `-re`: Read input at native frame rate (real-time pace). Without `-re`, `ffmpeg` pushes frames as fast as disk I/O allows and floods the server.
* `-stream_loop -1`: Loop the input video indefinitely.
* `-c copy`: Remux without re-encoding (near-zero CPU usage when streaming pre-encoded clips).
* `-tune ll`: Low-latency NVENC tuning (disables lookahead buffering).
* `-bf 0`: Disable B-frames (`DTS == PTS`).

---

## 3. NV12 Layout & Row Pitch (Quick Reference)

Hardware decoders (NVDEC) output **NV12** (YUV 4:2:0 semi-planar), **1.5 bytes per pixel**:
* **Y plane (luma):** `H × W` bytes (1 byte/pixel).
* **UV plane (chroma):** `(H / 2) × W` bytes — half height, half width, interleaved `[U0, V0, U1, V1, ...]`.
* **1080p NV12 size:** `1920 × 1080 × 1.5 = 3,110,400 bytes (~3.11 MB)` vs. `6.22 MB` for 1080p BGR.
* **Row Pitch (Stride):** GPU surfaces pad each row to an alignment boundary (e.g., 256 or 512 bytes), so `y_pitch >= W` and `uv_pitch >= W`.
  * Pixel `(x, y)` indexing:
    * `Y = src_y[y * y_pitch + x]`
    * `U = src_uv[(y >> 1) * uv_pitch + (x & ~1)]`
    * `V = src_uv[(y >> 1) * uv_pitch + (x & ~1) + 1]`

---

## 4. GStreamer Architecture

GStreamer is a C media framework that passes **buffers** (`GstBuffer`: pointer to CPU/GPU memory + PTS/DTS/duration metadata) through a directed graph of processing nodes.

### 4.0 Directed Graph Mental Model — What Are the "Nodes"?
**Not all 7 GStreamer concepts are nodes.** Only **Elements** (including `queue`, which is a specific element) are actual nodes in the graph. Everything else is a port, format rule, container, message channel, or lifecycle state around those nodes:

| GStreamer Term | Role in the Graph | Summary |
| :--- | :--- | :--- |
| **Element** | **Node** | A processing block that takes data in, performs one task, and sends data out. |
| **`queue`** | **Node** (a specific Element) | Holds a bounded buffer and splits downstream work onto a new OS thread. |
| **Pad** (`sink` / `src`) | **Port on a node** | Input port (`sink`) and output port (`src`) where directed links connect. |
| **Caps** | **Contract on an edge** | Exact data format allowed across a link (e.g., `1920x1080 NV12`). |
| **Bin** / **Pipeline** | **Container around nodes** | Groups multiple nodes together so they can be managed/started/stopped as one unit. |
| **Bus** | **Side channel** | Not part of the video path—a thread-safe message queue where nodes report errors/EOS to your C++ code. |
| **States** | **Lifecycle mode** | Operating state (`NULL`, `READY`, `PAUSED`, `PLAYING`) controlling whether the graph is active. |

Putting it together: you wire **Elements** (nodes) through their **Pads** (ports), GStreamer validates **Caps** (format compatibility) on each link, wraps the graph in a **Pipeline/Bin** (container), switches its **State** to `PLAYING`, and reads the **Bus** for errors/EOS.

### 4.1 Elements
The basic processing units. Each element performs one specific operation on incoming `GstBuffer`s and passes the output forward.
* **Source elements** (0 inputs, 1+ outputs): produce data. Examples: `rtspsrc`, `filesrc`, `videotestsrc`.
* **Filter / Transform elements** (1+ inputs, 1+ outputs): process or convert data. Examples: `rtph265depay` (extracts H.265 NAL units from RTP packets), `h265parse` (parses NAL headers and frames), `nvh265dec` (hardware NVDEC decode to GPU NV12), `nvvideoconvert` (GPU format/scale conversion).
* **Sink elements** (1+ inputs, 0 outputs): consume data at the end of the pipeline. Examples: `fakesink` (drops buffers for benchmarking), `fpsdisplaysink` (measures FPS), `appsink` (delivers `GstBuffer`s to your C++ application).

### 4.2 Pads
The input and output connection ports on an element through which `GstBuffer`s travel.
* **`sink` pad:** Input port of an element.
* **`src` pad:** Output port of an element.
* Linking `ElementA ! ElementB` connects `ElementA`'s `src` pad to `ElementB`'s `sink` pad.
* **Static pads:** Exist immediately when the element is instantiated (e.g., `nvh265dec` always has one `sink` pad and one `src` pad).
* **Dynamic pads:** Created only *after* streaming starts and the element discovers the streams inside the input (e.g., `rtspsrc` or `uridecodebin` cannot know whether a source contains video, audio, or both until it reads the SDP/container header).
  * In C++, you cannot link dynamic pads immediately at startup; instead, you attach a callback to the element's `pad-added` signal and link pads when the callback fires.

### 4.3 Caps (Capabilities)
A structured key-value description of the exact data format a pad can output or accept.
* Example:
  ```text
  video/x-raw(memory:CUDAMemory), format=(string)NV12, width=(int)1920, height=(int)1080, framerate=(fraction)30/1
  ```
* **Caps Negotiation:** Before data flows, GStreamer intersects the upstream `src` pad's supported caps with the downstream `sink` pad's supported caps to select a compatible format.
* If there is no intersection (e.g., GPU `NV12` directly into a CPU `BGR` element), negotiation fails and the pipeline stops with a `not-negotiated` error until you insert a converter element.
* **Capsfilter:** You can explicitly constrain caps between two elements in a pipeline string, e.g.:
  ```text
  nvh265dec ! "video/x-raw(memory:CUDAMemory),format=NV12" ! appsink
  ```

### 4.4 Bin & Pipeline
* **Bin (`GstBin`):** A container element that holds multiple child elements and exposes them as a single unit. Changing a Bin's state propagates the state change to all children inside it.
* **Pipeline (`GstPipeline`):** The top-level Bin of an application. In addition to holding elements, it manages the shared **clock** (for synchronization) and owns the **Bus**.

### 4.5 Bus
A thread-safe FIFO message queue attached to the `GstPipeline`.
* GStreamer elements execute on internal streaming threads. Instead of invoking application logic directly from worker threads, elements post `GstMessage` objects to the Bus:
  * `GST_MESSAGE_ERROR` (fatal failure + debug details)
  * `GST_MESSAGE_WARNING`
  * `GST_MESSAGE_EOS` (End of Stream)
  * `GST_MESSAGE_STATE_CHANGED`
* Your C++ main thread polls or watches the Bus to log errors, detect camera disconnects, and trigger clean shutdown.

### 4.6 States
Every element and pipeline transitions strictly one step at a time through 4 lifecycle states:
1. **`NULL`:** Inactive; no resources allocated.
2. **`READY`:** Global resources allocated (memory pools, device handles), but no stream is open.
3. **`PAUSED`:** Stream is open and the first buffer has reached the sink (**preroll**), ready to play, clock paused.
4. **`PLAYING`:** Clock is running and buffers flow continuously from source to sink.

Shutdown reverses the order: `PLAYING → PAUSED → READY → NULL`.

### 4.7 `queue` (Thread Boundaries)
* By default, linked elements run **synchronously on the same thread**: upstream's `push()` calls downstream's `chain()` function directly. If downstream takes 15 ms, upstream is blocked for 15 ms.
* Placing a `queue` element between two stages inserts a **bounded thread-safe FIFO buffer** and spawns a **new OS thread** on its `src` pad.
* Upstream pushes a buffer into the queue and returns immediately; downstream pulls buffers on its own thread. This prevents slow inference or encoding from blocking `rtspsrc` and dropping network packets.

---
## Multi-Camera Flow, `DTS == PTS`, and WebSocket Output

### 1. When Batching Happens (10-Camera Pipeline)
Streams are **not** batched before GStreamer or before decoding. Each camera has its own independent decode branch running in parallel, and **batching happens on the GPU *after* decoding**:

```text
cam1  -> rtspsrc -> depay -> h265parse -> nvh265dec (GPU NV12) ──┐
cam2  -> rtspsrc -> depay -> h265parse -> nvh265dec (GPU NV12) ──┼─► GPU Batcher -> [10, 3, 640, 640] -> YOLOv8n
...                                                               │
cam10 -> rtspsrc -> depay -> h265parse -> nvh265dec (GPU NV12) ──┘
```

* **CPU (cheap):** GStreamer unpacks tiny compressed RTP packets into H.265 NAL units per camera.
* **GPU NVDEC:** Each branch decodes H.265 directly into an NV12 frame in GPU VRAM (no raw pixel copy to CPU).
* **GPU Batcher:** Collects 1 decoded frame per camera (`nvstreammux` or custom C++ batcher), preprocesses NV12 → RGB, and feeds a single `[N, 3, 640, 640]` batch to YOLOv8n.

### 2. Strict `DTS == PTS` Order
* **DTS (Decoding Timestamp):** When the decoder decodes a frame.
* **PTS (Presentation Timestamp):** When the frame is displayed / processed by the tracker.
* Disabling B-frames (`-bf 0`) removes future-frame dependencies, so every frame is decoded in exact chronological capture order (`0, 1, 2, ...`). This eliminates decoder reordering delay and guarantees strictly increasing timestamps for the tracker.

### 3. WebSocket Event Output (Bigger Picture)
Your C++ engine (`multicam_app`) produces **two separate outputs**:
1. **RTSP Video Output:** Annotated video with boxes/IDs for human viewing (VLC / monitor).
2. **WebSocket JSON Output:** Lightweight machine-readable event messages (e.g., `zone_enter`, `line_cross`, `dwell_exceeded`) for other software.

* **Server:** Your C++ app (`multicam_app`) listening on a port (e.g., `ws://localhost:8080`).
* **Clients:** External consumers—browser dashboard (`index.html`), database loggers, alerting services, or Phase 4 VLM agents.
* **How it works:** A client sends **one** initial connection request to open a persistent, bidirectional TCP connection. After that, whenever the C++ Event Engine detects an event, it immediately **pushes** a JSON payload to all connected clients (millisecond latency, no HTTP polling, decoupled from the video thread).

----
## 5. Annotated Walkthrough of Your Step 1 GStreamer Command

```bash
gst-launch-1.0 -e \
  rtspsrc location=rtsp://localhost:8554/cam1 protocols=tcp latency=200 ! \
  rtph265depay ! h265parse ! nvh265dec ! \
  fpsdisplaysink video-sink=fakesink text-overlay=false sync=false -v
```

| Part | Role |
| :--- | :--- |
| `-e` | Sends an EOS event on `Ctrl+C` so pipelines (especially MP4 recorders) flush and finalize cleanly. |
| `rtspsrc ... protocols=tcp latency=200` | Connects to MediaMTX over TCP; keeps a 200 ms jitter buffer for incoming RTP packets. Creates a **dynamic** `src` pad once SDP is received. |
| `rtph265depay` | Strips RTP packet headers and reassembles raw H.265 NAL units. |
| `h265parse` | Parses VPS/SPS/PPS headers and aligns the byte stream into complete access units (frames) with proper caps. |
| `nvh265dec` | Decodes H.265 frames on your RTX 4050 NVDEC hardware into `NV12` buffers in GPU memory (`memory:CUDAMemory`). |
| `fpsdisplaysink video-sink=fakesink` | Measures incoming frame rate and discards decoded frames via `fakesink` (no display overhead). |
| `sync=false` | Disables clock pacing at the sink so you measure maximum decode/pipeline throughput rather than throttling to wall-clock PTS. |
| `-v` | Prints all negotiated **Caps** on every pad—essential for verifying zero-copy GPU memory (`memory:CUDAMemory` / `NVMM`) vs. accidental CPU copies. |

### Essential Debugging Commands
* Verbose logs per plugin: `GST_DEBUG=*:3,rtspsrc:4,nvcodec:5 gst-launch-1.0 ...`
* Export pipeline graph as `.dot` (render with Graphviz `dot -Tpng`):
  ```bash
  GST_DEBUG_DUMP_DOT_DIR=/tmp/gst_dots gst-launch-1.0 ...
  dot -Tpng /tmp/gst_dots/*.dot -o pipeline.png
  ```

---

## 6. Quick Self-Check Before Part 2 (Setup)
1. If a stream has `I, B, B, P` frames (`0, 1, 2, 3` in display order), what order does the decoder receive them in, and why does `-bf 0` eliminate that?
2. Why can't you link `rtspsrc`'s output pad immediately before the pipeline starts?
3. What does `sync=false` change on a sink element during benchmarking?
4. Why do we insert a `queue` element between a live network source (`rtspsrc`) and a heavy downstream processing block?
