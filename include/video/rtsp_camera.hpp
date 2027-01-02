#pragma once

#include "video/fps_meter.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace edge_ai::video {

struct RtspCameraConfig {
  int camera_id{0};
  std::string name{"cam0"};
  std::string rtsp_url;
  int latency_ms{200};
  bool use_tcp{true};
};

// Immutable once published via shared_ptr<const Nv12Frame>
struct Nv12Frame {
  int camera_id{0};
  std::uint64_t seq{0};
  std::int64_t pts_ns{-1};
  std::chrono::steady_clock::time_point arrival_time;

  int width{0};
  int height{0};
  int y_pitch{0};           // bytes per Y row (>= width)
  int uv_pitch{0};          // bytes per UV row (>= width)
  std::size_t uv_offset{0}; // bytes per UV row (>= width)

  // wons btoh y and uv planes in one contigous allocation
  std::vector<std::uint8_t> data;

  [[nodiscard]] const std::uint8_t *y_plane() const noexcept {
    return data.empty() ? nullptr : data.data();
  }

  [[nodiscard]] const std::uint8_t *uv_plane() const noexcept {
    return (data.empty() || uv_offset >= data.size()) ? nullptr
                                                      : data.data() + uv_offset;
  }

  [[nodiscard]] bool valid() const noexcept {
    return width > 0 && height > 0 && (width % 2 == 0) && (height % 2 == 0) &&
           y_pitch >= width && uv_pitch >= width &&
           uv_offset >= static_cast<std::size_t>(y_pitch) * height &&
           data.size() >=
               uv_offset + static_cast<std::size_t>(uv_pitch) * (height / 2);
  }
};

class RtspCamera {
public:
  explicit RtspCamera(RtspCameraConfig config);
  ~RtspCamera();

  // Non-copyable & non-movable: GStreamer C callbacks hold `this` pointer
  RtspCamera(const RtspCamera &) = delete;
  RtspCamera &operator=(const RtspCamera &) = delete;
  RtspCamera(RtspCamera &&) = delete;
  RtspCamera &operator=(RtspCamera &&) = delete;

  // starts gstreamer pipelin + bus watcher thread
  bool start();

  // safely stops pipeline and joins bus thread (idempotent)
  void stop();

  // lock free freindly snapshot: return nullptr until frist valid frame arrives
  [[nodiscard]] std::shared_ptr<const Nv12Frame> latest_frame() const;
  // Returns latest frame ONLY if seq > last_seq (avoids re-inferring stale
  // frames)
  [[nodiscard]] std::shared_ptr<const Nv12Frame>
  latest_frame_if_new(std::uint64_t last_seq) const;
  [[nodiscard]] bool is_running() const noexcept { return running_.load(); }
  [[nodiscard]] bool is_healthy() const noexcept { return healthy_.load(); }
  [[nodiscard]] double fps() const { return fps_meter_.fps(); }
  [[nodiscard]] std::uint64_t total_frames() const {
    return fps_meter_.total_frames();
  }
  [[nodiscard]] const RtspCamera *config() const noexcept { return config_; }

private:
  // PIMPL hides GStreamer/GLib headers from C++/CUDA callers
  struct Impl;
  std::unique_ptr<Impl> impl_;

  RtspCameraConfig config_;
  FpsMeter fps_meter_;

  std::atomic<bool> running_{false};
  std::atomic<bool> healthy_{false};

  mutable std::mutex frame_mutex_;
  std::shared_ptr<const Nv12Frame> latest_frame_;
  std::uint64_t next_seq_{0};
};

} // namespace edge_ai::video