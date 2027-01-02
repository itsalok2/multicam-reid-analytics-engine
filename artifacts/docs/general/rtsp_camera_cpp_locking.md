### 1. Buffer-Pool Hygiene (Why we call `unmap` + `unref` immediately)
* `nvh265dec` does **not** allocate brand-new memory for every frame. At startup, it allocates a **fixed pool** of reusable buffers (for example, 4–8 buffers).
* When `gst_app_sink_pull_sample()` gives you a `sample`, you are temporarily **borrowing** one buffer from that pool.
* Until you call `gst_video_frame_unmap()` and `gst_sample_unref()`, the decoder **cannot reuse** that buffer. If you hold onto buffers too long (or wait on a lock while holding one), the pool empties and the decoder stalls.
* Therefore, the instant `memcpy` finishes copying the pixels into our own `frame->data`, we immediately call `unmap` and `unref` so GStreamer gets its buffer back right away.

---

### 2. Lock Hygiene (Why we lock `frame_mutex_` only for the 2-line swap)
* Two threads share `frame_mutex_`:
  * **GStreamer thread** writes `latest_frame_`.
  * **Main thread** reads `latest_frame_`.
* While one thread holds the mutex, the other thread is **blocked**.
* Copying 3.11 MB of NV12 pixels + unmapping takes hundreds of microseconds. If we held `frame_mutex_` during that work, the main thread would sit idle waiting.
* Instead, we prepare the entire `Nv12Frame` **outside** the lock, free the GStreamer sample **outside** the lock, and then acquire `frame_mutex_` for just **2 lines** (`seq` increment + `std::shared_ptr` pointer swap)—which takes a few **nanoseconds** and practically never blocks the main thread.

---

### 1. What is a `GstSample`?
`GstSample` is a small GStreamer wrapper struct that bundles **two things** for one decoded frame:
1. **`GstBuffer*`** — the actual raw NV12 pixel bytes + timestamp (`PTS`).
2. **`GstCaps*`** — the format description of those bytes (`NV12, 1920×1080`).

`gst_app_sink_pull_sample()` hands you a `GstSample*` (incrementing its reference count). Calling `gst_sample_unref(sample)` decrements the reference count so GStreamer can free/reuse that buffer for the next frame.

---

### 2. Why We Build `frame` Outside the Lock
Compare the two ways:

* **Bad way (holds lock during copy):**
  1. Lock `frame_mutex_` *(main thread is now blocked)*.
  2. `memcpy` 3.11 MB directly into `latest_frame_` *(takes ~500,000 ns)*.
  3. Unlock `frame_mutex_`.
  → Main thread waits ~500,000 ns every frame.

* **Our way (lock only for pointer swap):**
  1. Create a **local** `auto frame = std::make_shared<Nv12Frame>();` *(no other thread can see it yet, so no lock needed)*. **(is this good to do?)**
  2. `memcpy` 3.11 MB into `frame->data` + call `gst_sample_unref(sample)` *(main thread keeps reading the previous `latest_frame_` with zero waiting)*.
  3. Lock `frame_mutex_`.
  4. `latest_frame_ = std::move(frame);` *(just overwrites a pointer—takes ~10 ns)*.
  5. Unlock `frame_mutex_`.

