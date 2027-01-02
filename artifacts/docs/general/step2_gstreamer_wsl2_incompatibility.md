# Step 2 Architecture Note: Why We Have a GPU → CPU → GPU Hop (Ubuntu 22.04 / WSL2)

## 1. Current Frame Path vs. Ideal Zero-Copy Path

Right now, each video frame travels through the system like this:

```text
Current (Ubuntu 22.04 + GStreamer 1.20):
H.265 bytes ──► nvh265dec (GPU NVDEC) ──► CPU RAM (Nv12Frame) ──► GPU (cudaMemcpyAsync) ──► NV12 CUDA kernel ──► TensorRT

Ideal (Zero-Copy):
H.265 bytes ──► Hardware Decoder (GPU NVDEC) ──► NV12 CUDA kernel (GPU) ──► TensorRT (GPU)
```

Step-by-step breakdown of the current path:
1. **`nvh265dec` (GPU — NVDEC):** Decodes compressed H.265 bytes into raw **NV12** pixels on the RTX 4050 hardware decoder.
2. **Download to CPU RAM (`appsink`):** Because we request `video/x-raw,format=NV12` (system memory, not `memory:CUDAMemory`), GStreamer downloads the decoded NV12 frame to CPU RAM. `RtspCamera::on_new_sample()` copies it into `Nv12Frame::data`.
3. **Upload back to GPU (`multicam_app.cpp`):** `cudaMemcpyAsync` copies the NV12 bytes from CPU RAM back into GPU VRAM.
4. **GPU Preprocess & Inference:** `launch_fused_preprocess_nv12_kernel` converts NV12 into a `640×640` normalized RGB float tensor (`CHW`), and **TensorRT** runs YOLOv8n directly on that GPU tensor.

---

## 2. Why Not Stay on the GPU? (The Exact Technical Cause)

This limitation comes from **two environment constraints** on Ubuntu 22.04 + WSL2:

1. **Missing CUDA headers in Ubuntu 22.04's GStreamer 1.20:**
   * `nvh265dec` *is* capable of keeping decoded frames on the GPU using caps `video/x-raw(memory:CUDAMemory), format=NV12`.
   * However, to extract the raw GPU device pointer (`uint8_t*` / `CUdeviceptr`) from a `GstBuffer` in C++—and ensure GStreamer shares the **same CUDA context** as our CUDA kernel and TensorRT—our code needs `<gst/cuda/gstcudamemory.h>` and `<gst/cuda/gstcudacontext.h>`.
   * GStreamer only made `libgstcuda` a public C API starting in **GStreamer 1.22+**. Ubuntu 22.04's `apt` ships **GStreamer 1.20**, so `/usr/include/gstreamer-1.0/gst/cuda/` does not exist on this system.
2. **No DeepStream / NVMM on WSL2 without extra setup:**
   * NVIDIA DeepStream solves zero-copy with its own `NVMM` memory type (`NvBufSurface`), but running DeepStream's `nvv4l2decoder`/NVMM plugins on WSL2 requires extra setup/containers and can have display/runtime quirks compared to standard `nvh265dec`.

---

## 3. Performance Impact (Why This Trade-Off Is Fine for Now)

A 1080p **NV12** frame is compact (**1.5 bytes/pixel** instead of 3 bytes/pixel for RGB/BGR):

| Metric | Value |
| :--- | :--- |
| 1080p NV12 frame size | **3.11 MB** (`1920 × 1080 × 1.5`) |
| Single-frame PCIe transfer (`cudaMemcpyAsync`) | **~0.2 ms** |
| Bandwidth for 4 × 1080p @ 30 FPS (120 FPS total) | **~373 MB/s** (~2% of PCIe 4.0 bandwidth) |

* The CPU hop is small enough that it will **not** bottleneck 4–8 cameras at 30 FPS.
* It avoids spending hours compiling GStreamer 1.24 from source before the core multi-camera tracking pipeline is working.
* **Clean isolation:** All GStreamer code is hidden inside `src/video/rtsp_camera.cpp` (via PIMPL). Upgrading to zero-copy later only requires changing that one file—your NV12 CUDA kernel, TensorRT engine, and tracker stay untouched.

---

## 4. How to Upgrade to True GPU → GPU Zero-Copy Later

| Option | How It Works | When to Use |
| :--- | :--- | :--- |
| **1. NVIDIA DeepStream (`NVMM`)** | Uses `nvv4l2decoder` + `nvbufsurface.h` to pass raw GPU pointers directly between decode, preprocess, and inference. | Production Linux / Jetson / Docker deployment (Phase 2 Step 15). |
| **2. GStreamer 1.22+** | Ships public `<gst/cuda/gstcudamemory.h>` headers so `appsink` with `memory:CUDAMemory` gives a `CUdeviceptr` directly. | Native Ubuntu 24.04 or custom-built GStreamer without DeepStream. |
| **3. NVIDIA Video Codec SDK (`nvcuvid`)** | Calls NVDEC directly from C++/CUDA and outputs a `CUdeviceptr` in NV12 with no GStreamer layer. | Ultra-low-latency custom C++ engine (e.g., Path A 10 × 1080p @ 120 FPS). |
