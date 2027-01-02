# Step 2 Core Learning Guide — GStreamer C++ & `RtspCamera`

A self-contained, plain-English reference for everything in Step 2 (`include/video/fps_meter.hpp`, `include/video/rtsp_camera.hpp`, and `src/video/rtsp_camera.cpp`). Every term is defined right where it is used so you do not have to scroll up and down.

---

## 1. The Big Picture: What `rtsp_camera.cpp` Builds

Our C++ class builds and runs this exact chain for each camera:

```text
rtspsrc  ──►  rtph265depay  ──►  h265parse  ──►  nvh265dec  ──►  capsfilter (NV12)  ──►  appsink
```

| Element | Role | Plain Meaning |
| :--- | :--- | :--- |
| **`rtspsrc`** | Source | Connects to `rtsp://localhost:8554/cam1`, runs the RTSP/SDP handshake, and outputs raw RTP network packets. |
| **`rtph265depay`** | Filter | **Depay = De-packetizer.** Unwraps RTP network packets back into raw H.265 video bytes. |
| **`h265parse`** | Filter | Reads the H.265 bitstream headers (VPS/SPS/PPS, frame boundaries) and prepares clean access units for the decoder. |
| **`nvh265dec`** | Filter | NVIDIA's hardware H.265 decoder (NVDEC on your RTX 4050). Decodes compressed H.265 into raw `NV12` frames. |
| **`capsfilter`** | Filter | Forces the output format to `video/x-raw,format=NV12` so `appsink` always receives predictable NV12 pixels. |
| **`appsink`** | Sink | Endpoint that hands each decoded frame buffer to your C++ callback (`on_new_sample`). |

---

## 2. Core GStreamer & C++ Concepts (Quick Definitions)

* **Element:** A single processing block (e.g., `rtspsrc`, `nvh265dec`, `appsink`).
* **Pad:** An input or output connection port on an element.
  * **`src` pad** = **output** port (data leaves here).
  * **`sink` pad** = **input** port (data enters here).
  * **Static pad:** Exists immediately when the element is created (e.g., `rtph265depay` always has 1 `sink` pad and 1 `src` pad).
  * **Dynamic pad:** Does **not** exist at startup. Created only *after* the network stream connects and the element discovers what tracks exist (e.g., `rtspsrc` creates dynamic `src` pads for video and/or audio).
* **Caps (Capabilities):** A key-value format description attached to a pad.
  * Example from `rtspsrc`: `"application/x-rtp, media=video, encoding-name=H265"`
  * Example after `nvh265dec`: `"video/x-raw, format=NV12, width=1920, height=1080"`
* **Bin / Pipeline:** A container that holds multiple elements and manages them as one unit. A `GstPipeline` is the top-level Bin that also owns the clock and the **Bus**.
* **Bus (`GstBus`):** A thread-safe message queue owned by the pipeline. Worker threads post errors, warnings, and **EOS** (End of Stream) onto the bus; our `bus_thread` reads them safely.
* **Pipeline States:** Every pipeline moves step-by-step:
  `NULL` (inactive) → `READY` (resources allocated) → `PAUSED` (stream open, first frame buffered) → `PLAYING` (frames flowing). Stopping goes in reverse back to `NULL`.
* **PIMPL (`struct RtspCamera::Impl`):** "Pointer to Implementation." Keeps all GStreamer/GLib pointers (`pipeline`, `depay`, `bus`, `bus_thread`) hidden inside `rtsp_camera.cpp` so `.hpp` callers and CUDA files never have to include `<gst/gst.h>`.
* **`gpointer` & `user_data`:**
  * `gpointer` is GLib's typedef for `void*` (a generic raw pointer).
  * GStreamer is a C library, so callbacks must be `static` functions (they have no `this` pointer). When registering a callback, we pass `this` (our `RtspCamera*`); GStreamer stores it as `gpointer user_data` and passes it back every time the callback runs, where we cast it back with `static_cast<RtspCamera*>(user_data)`.
* **Reference Counting (`_unref` / `_free`):** GStreamer objects are reference-counted in C (not RAII). Any function that gives you a new reference (`get_static_pad`, `get_current_caps`, `pull_sample`, `get_bus`, `timed_pop_filtered`) increments the refcount—you **must** call the matching `*_unref()` when done or you leak memory.

---

## 3. Section-by-Section Function Reference (`src/video/rtsp_camera.cpp`)

### Part A — Creating & Starting the Pipeline (`RtspCamera::start`)

| Function / Macro | Plain Meaning | Key Detail |
| :--- | :--- | :--- |
| `std::call_once(..., gst_init)` | Initializes the GStreamer library **once** across all cameras. | Safe even if multiple cameras call `start()`. |
| `gst_pipeline_new(name)` | Creates an empty top-level `GstPipeline`. | Owns all elements added to it later. |
| `gst_element_factory_make(type, name)` | Instantiates one element by plugin name (e.g., `"nvh265dec"`). | Returns `nullptr` if the plugin is missing. |
| `g_object_set(elem, key, val, ..., nullptr)` | Sets configuration properties on an element (`location`, `latency`, `drop`, `max-buffers`, `sync`). | **Must end with `nullptr`** (variadic C function). |
| `gst_util_set_object_arg(G_OBJECT(src), "protocols", "tcp")` | Sets an enum/flag property using its human-readable string (`"tcp"`). | Forces TCP so localhost doesn't drop UDP packets. |
| `gst_caps_from_string("video/x-raw,format=NV12")` | Parses a text format description into a `GstCaps*` object. | Must call `gst_caps_unref()` after passing it to `capsfilter`. |
| `gst_bin_add_many(GST_BIN(pipeline), ..., nullptr)` | Adds all created elements into the pipeline container. | Pipeline now owns them; **must end with `nullptr`**. |
| `gst_element_link_many(depay, parse, dec, capsflt, sink, nullptr)` | Connects all **static** elements in order: `depay → parse → dec → capsflt → sink`. | Does **not** link `rtspsrc → depay` because `rtspsrc` has no output pad yet. |
| `gst_element_get_bus(pipeline)` | Gets a reference to the pipeline's message queue (`GstBus*`). | Must call `gst_object_unref(bus)` in `stop()`. |
| `g_signal_connect(src, "pad-added", G_CALLBACK(&Impl::on_pad_added), this)` | Tells `rtspsrc`: *"When a network track appears and you create an output pad, call `on_pad_added` and pass `this` as `user_data`."* | Handles dynamic pad linking at runtime. |
| `gst_app_sink_set_callbacks(GST_APP_SINK(sink), &callbacks, this, nullptr)` | Registers `on_new_sample` to run every time a decoded NV12 frame reaches `appsink`. | Faster than GLib signals (`emit-signals=FALSE`). |
| `gst_element_set_state(pipeline, GST_STATE_PLAYING)` | Starts the pipeline (`NULL → READY → PAUSED → PLAYING`). | Returns `GST_STATE_CHANGE_FAILURE` on immediate startup error. |

---

### Part B — Dynamic Pad Linking (`Impl::on_pad_added`)

Why this runs: `rtspsrc` discovers tracks only after connecting to the camera. Data flows **out of `rtspsrc`** and **into `rtph265depay`**:

```text
rtspsrc  [new_pad (src)]  ────►  [sink_pad (sink)]  rtph265depay
```

Suppose `new_pad` has caps: `"application/x-rtp, media=video, encoding-name=H265"`.

| Function / Macro | Plain Meaning | Example / Notes |
| :--- | :--- | :--- |
| `gst_element_get_static_pad(depay, "sink")` | Gets a pointer to `rtph265depay`'s **input** (`sink`) pad. | Must call `gst_object_unref(sink_pad)` before returning. |
| `gst_pad_is_linked(sink_pad)` | Checks whether `depay`'s input is already connected. | If `true`, return early so we don't link twice. |
| `gst_pad_get_current_caps(new_pad)` | Gets the active format (`GstCaps*`) on `new_pad`. | May return `nullptr` if negotiation isn't finished yet. |
| `gst_pad_query_caps(new_pad, nullptr)` | Fallback: asks `new_pad` what formats it can produce. | Must call `gst_caps_unref(caps)` when done. |
| `gst_caps_get_size(caps)` | Returns how many format entries exist inside `caps`. | Guard against empty caps (`> 0`). |
| `gst_caps_get_structure(caps, 0)` | Grabs the 1st key-value block (`GstStructure*`) inside `caps`. | Borrowed pointer—do **not** free it separately. |
| `gst_structure_get_name(s)` | Reads the main media type before the first comma. | Returns `"application/x-rtp"`. |
| `gst_structure_get_string(s, "media")` | Reads the string value of key `media`. | Returns `"video"` (or `"audio"`, which we ignore). |
| `gst_structure_get_string(s, "encoding-name")` | Reads the codec name from key `encoding-name`. | Returns `"H265"` (or `nullptr` if unspecified). |
| `gst_pad_link(new_pad, sink_pad)` | Physically connects `rtspsrc`'s output pad to `rtph265depay`'s input pad. | Starts RTP H.265 packets flowing downstream. |
| `GST_PAD_LINK_FAILED(ret)` | Macro that returns `true` if `gst_pad_link` failed. | Logs the error code if linking fails. |
| `gst_caps_unref(caps)` / `gst_object_unref(sink_pad)` | Decrements refcounts and frees memory when unused. | Prevents memory leaks. |

---

### Part C — Reading Decoded NV12 Frames (`Impl::on_new_sample`)

Runs on **GStreamer's internal streaming thread** for every decoded frame.

| Function / Macro | Plain Meaning | Key Detail |
| :--- | :--- | :--- |
| `GST_FLOW_FLUSHING` / `GST_FLOW_OK` | Return status sent back to GStreamer. | Return `GST_FLOW_FLUSHING` if `stop()` was called; otherwise `GST_FLOW_OK`. |
| `gst_app_sink_pull_sample(sink)` | Pulls the latest decoded `GstSample*` (a wrapper holding `GstCaps` + `GstBuffer`). | Owned reference—must call `gst_sample_unref(sample)` when done. |
| `gst_sample_get_caps(sample)` | Gets the frame's exact format metadata (width, height, NV12). | Borrowed pointer—do **not** unref. |
| `gst_sample_get_buffer(sample)` | Gets the raw `GstBuffer*` containing frame bytes and timestamps. | Borrowed pointer—do **not** unref. |
| `gst_video_info_from_caps(&vinfo, caps)` | Parses `GstCaps` into a structured `GstVideoInfo` (format, width, height, plane layout). | Verified with `GST_VIDEO_INFO_FORMAT(&vinfo) == GST_VIDEO_FORMAT_NV12`. |
| `gst_video_frame_map(&vframe, &vinfo, buffer, GST_MAP_READ)` | Maps the buffer memory for safe CPU read access and populates plane pointers + row strides. | Must always pair with `gst_video_frame_unmap(&vframe)`. |
| `GST_VIDEO_FRAME_WIDTH(&vframe)` / `HEIGHT` | Reads decoded image width and height in pixels (e.g., `1920`, `1080`). | Checked for `> 0` and even (`% 2 == 0` required for NV12 4:2:0). |
| `GST_VIDEO_FRAME_PLANE_STRIDE(&vframe, 0 / 1)` | Reads **row stride (pitch) in bytes** for Plane 0 (Y) and Plane 1 (UV). | Can be **larger than `width`** due to GPU alignment padding. |
| `GST_VIDEO_FRAME_PLANE_DATA(&vframe, 0 / 1)` | Gets raw byte pointers to Plane 0 (Y) and Plane 1 (UV). | Copied **row by row** (`memcpy` of `w` bytes per row) to strip padding cleanly. |
| `GST_BUFFER_PTS(buffer)` | Reads the frame's **Presentation Timestamp** in nanoseconds (media time). | Checked with `GST_CLOCK_TIME_IS_VALID(pts)` before casting; `-1` if invalid. |
| `gst_video_frame_unmap(&vframe)` & `gst_sample_unref(sample)` | Unmaps memory and returns the buffer to GStreamer's buffer pool. | Done **before** locking `frame_mutex_` so GStreamer never stalls. |

---

### Part D — Watching for Errors & Disconnects (`Impl::bus_loop`)

Runs on `impl_->bus_thread` so one dead camera never crashes the process.

| Function / Macro | Plain Meaning | Key Detail |
| :--- | :--- | :--- |
| `gst_bus_timed_pop_filtered(bus, 100 * GST_MSECOND, mask)` | Waits up to **100 ms** for an `ERROR`, `EOS`, or `WARNING` message. | The 100 ms timeout lets `stop()` exit the loop quickly without deadlocking. |
| `GST_MESSAGE_TYPE(msg)` | Inspects what kind of message arrived (`ERROR`, `EOS`, or `WARNING`). | `ERROR` or `EOS` marks `healthy_ = false` and exits the bus loop. |
| `gst_message_parse_error(msg, &err, &dbg)` | Extracts the human-readable error string (`err->message`) and debug string. | Same pattern for `gst_message_parse_warning`. |
| `g_error_free(err)` / `g_free(dbg)` / `gst_message_unref(msg)` | Frees GLib/GStreamer allocated strings and the message object. | Prevents memory leaks on errors/warnings. |

---

### Part E — Safe Shutdown Order (`RtspCamera::stop`)

The exact sequence in `stop()` prevents crashes, deadlocks, and use-after-free bugs:

1. `if (!running_.exchange(false)) return;` — Atomically flips `running_` to `false` and guarantees `stop()` only runs once (safe if called explicitly and again in `~RtspCamera()`).
2. `healthy_.store(false);` — Immediately marks the camera unhealthy for readers.
3. `bus_thread.join();` — Waits for `bus_loop` to exit (≤ 100 ms) **while `bus` is still alive** (prevents use-after-free).
4. `gst_element_set_state(pipeline, GST_STATE_NULL);` — Stops all GStreamer streaming threads so `on_new_sample` / `on_pad_added` can never fire again.
5. `gst_object_unref(bus);` then `gst_object_unref(pipeline);` — Releases all GStreamer resources cleanly.

---

## 4. Concurrency & Byte-Corruption Protections Built In

1. **No torn reads / write corruption (`std::shared_ptr<const Nv12Frame>`):**
   * `on_new_sample` allocates and fills a brand-new `Nv12Frame` completely *before* acquiring `frame_mutex_`, then swaps `latest_frame_` in nanoseconds.
   * The main thread copies the `shared_ptr<const Nv12Frame>` under the lock and immediately unlocks. Because the object is `const` and ref-counted, GStreamer can never overwrite bytes while your inference thread uploads them to the GPU.
2. **No NV12 stride/alignment corruption:**
   * Always reads `src_y_stride` and `src_uv_stride` from `GstVideoFrame` and copies row-by-row instead of assuming `stride == width`.
3. **No latency buildup (`max-buffers=2, drop=TRUE, sync=FALSE` on `appsink`):**
   * If inference briefly lags, `appsink` drops the oldest unread frame instead of growing RAM or lagging seconds behind live video.
4. **No dangling `this` pointer (`= delete` on copy/move):**
   * Because GStreamer C callbacks hold raw `this` in `user_data`, `RtspCamera` cannot be copied or moved in memory (store it in `std::unique_ptr<RtspCamera>`).
