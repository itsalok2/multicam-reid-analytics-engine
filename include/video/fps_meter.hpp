#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>

namespace edge_ai::video {

class FpsMeter {
public:
  using clock = std::chrono::steady_clock;
  using TimePoint = clock::time_point;

  // window_size: rolling frame count; stall_timeout_sec: report 0 FPS if camera
  // freezes
  explicit FpsMeter(std::size_t window_size = 60,
                    double stall_timeout_sec = 2.0)
      : window_size_(std::max<std::size_t>(window_size, 2)),
        stall_timeout_sec_(stall_timeout_sec > 0.0 ? stall_timeout_sec : 2.0) {}

  // Called by GStreamer streaming thread on every received frame
  void tick() {
    const auto now = clock::now();
    std::lock_guard<std::mutex> lock(mutex_);

    timestamps_.push_back(now);
    if (timestamps_.size() > window_size_) {
      timestamps_.pop_front();
    }
    ++total_frames_;
  }

  // Called by main/logging thread — safe to call concurrently with tick()
  [[nodiscard]] double fps() const {
    const auto now = clock::now();
    std::lock_guard<std::mutex> lock(mutex_);

    if (timestamps_.size() < 2) {
      return 0.0;
    }

    // Edge case: camera stalled/disconnected -> don't report stale FPS
    const double since_last =
        std::chrono::duration<double>(now - timestamps_.back()).count();
    if (since_last > stall_timeout_sec_) {
      return 0.0;
    }

    const double span_sec =
        std::chrono::duration<double>(timestamps_.back() - timestamps_.front())
            .count();
    if (span_sec <= 0.0) {
      return 0.0;
    }

    // N timestamps span (N - 1) frame intervals
    return static_cast<double>(timestamps_.size() - 1) / span_sec;
  }

  [[nodiscard]] std::uint64_t total_frames() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return total_frames_;
  }

  // Call when a camera reconnects so old timestamps don't skew the window
  void reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    timestamps_.clear();
    total_frames_ = 0;
  }

private:
  const std::size_t window_size_;
  const double stall_timeout_sec_;

  mutable std::mutex mutex_;
  std::deque<TimePoint> timestamps_;
  std::uint64_t total_frames_{0};
};

} // namespace edge_ai::video