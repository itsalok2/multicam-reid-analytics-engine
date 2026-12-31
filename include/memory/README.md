# GPU & Host Memory — Beginner's Reference Notes

Key takeaways from building `device_buffer.hpp`, `host_pinned_buffer.hpp`, and `cuda_pinned_allocator.hpp`.

---

## 1. The Overall Picture: CPU RAM vs. GPU VRAM

CPU and GPU have **separate physical memory chips** connected by the PCIe slot. Data is **copied** between them (not moved by address):

1. **CPU writes input into `HostPinnedBuffer` (CPU RAM):** Camera/video decoder writes raw pixels (`uint8_t`) into pinned CPU RAM.
2. **GPU DMA copies `HostPinnedBuffer` → `DeviceBuffer` (CPU RAM → GPU VRAM):** `cudaMemcpyAsync` copies the bytes over PCIe into GPU VRAM.
3. **GPU runs inference** on `DeviceBuffer`, then copies results back (`DeviceBuffer` → `HostPinnedBuffer`) so the CPU can read them.

### Why `cudaMallocHost` (Pinning CPU RAM)?
* Normal C++ `new` gives **pageable** RAM: Linux can move its physical address or swap it to disk. The GPU's DMA hardware cannot safely read memory that might move, so CUDA must copy it **twice** (CPU → hidden locked buffer → GPU).
* `cudaMallocHost` **pins (locks)** the RAM pages at fixed physical addresses. Now the GPU's DMA hardware reads directly from CPU RAM in **one copy** (~2x faster, and non-blocking with `cudaMemcpyAsync`).

---

## 2. The 3 Classes & Why Not `std::unique_ptr`

| Class | Where It Lives | Allocator / Free | Purpose |
| :--- | :--- | :--- | :--- |
| `DeviceBuffer<T>` | GPU VRAM | `cudaMalloc` / `cudaFree` | Manages GPU arrays. CPU cannot read/write it directly (would segfault). |
| `HostPinnedBuffer<T>` | Pinned CPU RAM | `cudaMallocHost` / `cudaFreeHost` | 1D contiguous array in pinned CPU RAM with `buf[i]` access. |
| `CudaPinnedAllocator<T>` | Pinned CPU RAM | `cudaMallocHost` / `cudaFreeHost` | Plugs into `std::vector<T, CudaPinnedAllocator<T>>` so you get full `std::vector` features backed by pinned RAM. |

* **Smart pointer is a concept (RAII):** Wrap a raw pointer in a `class` so its destructor (`~ClassName()`) automatically frees memory when leaving `{ }` scope.
* **Why custom classes instead of `std::unique_ptr`:** `std::unique_ptr` only stores `data_` and calls `delete`. Our classes add `count_`, `capacity_bytes_`, `size()`, `size_bytes()`, `resize()`, and `cudaFree`/`cudaFreeHost`.

---

## 3. Essential C++ Mechanics to Remember

### `reset()` and `resize(new_count)`
* **`reset()`:** Frees the buffer (`cudaFree` / `cudaFreeHost`), sets `data_ = nullptr`, and zeros `count_` and `capacity_bytes_`. Reused in the destructor, move assignment, and `resize()`.
* **`resize(new_count)`:** Only re-allocates if `new_count * sizeof(T) > capacity_bytes_`. If the new size already fits, it just updates `count_ = new_count` in **0 nanoseconds** — avoiding slow `cudaMallocHost` calls inside a 60–120 FPS video loop.

### Why Move Constructor & Move Assignment Are Written Manually
* Writing a destructor or `= delete` on copy disables compiler-generated moves.
* Even if generated, a default move would copy `data_` without setting `other.data_ = nullptr;` (causing a **double-free crash**) and without calling `reset()` on `this` first (causing a **memory leak**).

### `operator[]` and the Two `const` Keywords (`HostPinnedBuffer` only)
```cpp
T &operator[](size_t idx) { return data_[idx]; }              // Read & write
const T &operator[](size_t idx) const { return data_[idx]; } // Read-only
```
* Returning `T &` (reference) returns the actual memory slot so `buf[0] = 3.14f;` writes directly to RAM.
* **2nd `const` (end):** Promises not to modify the `HostPinnedBuffer` object (required when passing `const HostPinnedBuffer&` to functions).
* **1st `const` (front):** Blocks modifying the returned element (`buf[0] = 5;` is forbidden on a `const` buffer).
* `DeviceBuffer` omits `operator[]` because CPU code cannot dereference GPU VRAM pointers.

### `[[nodiscard]]`
* Tells the compiler to warn if a caller ignores the return value (e.g., calling `buf.size();` or `allocate(n);` without storing the result).

---

## 4. `CudaPinnedAllocator::allocate(n)` Breakdown

```cpp
[[nodiscard]] pointer allocate(size_type n) {
  if (n == 0) return nullptr;
  if (n > std::numeric_limits<size_type>::max() / sizeof(T)) {
    throw std::bad_array_new_length();
  }

  void *ptr = nullptr;
  cudaError_t status = cudaMallocHost(&ptr, n * sizeof(T));
  if (status != cudaSuccess) {
    throw std::bad_alloc();
  }
  return static_cast<pointer>(ptr);
}
```

### Overflow Check: `n > std::numeric_limits<size_type>::max() / sizeof(T)`
* **`size_type` (`size_t`)** is **always** an unsigned 64-bit integer (`0` to `18,446,744,073,709,551,615` on 64-bit Linux) used for counts and byte sizes.
* **`n`** = number of items (e.g., for 1080p RGB: `n = 1920 * 1080 * 3 = 6,220,800`).
* **`sizeof(T)`** = bytes per item (`1` for `uint8_t`, `4` for `float` / `int`, `8` for `double`).
* Checking `n > max / sizeof(T)` prevents `n * sizeof(T)` from overflowing `size_t` into a tiny number if a bug (like `-1` cast to `size_t`) passes a huge `n`.

### Why `void *ptr = nullptr;` and `&ptr`?
* `cudaMallocHost` returns the error code (`cudaError_t status`) via `return`, so it writes the new pinned RAM address into `ptr` via `&ptr`.
* `void*` is a typeless raw address; `static_cast<pointer>(ptr)` converts it to `T*` so `std::vector` knows each element is `sizeof(T)` bytes wide.
