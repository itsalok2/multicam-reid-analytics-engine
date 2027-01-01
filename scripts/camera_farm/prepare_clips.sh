#!/usr/bin/env bash
set -euo pipefail

mkdir -p data/cams

encode_1080p30() {
    local src="$1"
    local dst="$2"
    echo "[+] Encoding $src -> $dst (1080p30 H.265, GOP=30, bf=0)"
    ffmpeg -y -hide_banner -loglevel warning \
         -i "$src" \
         -vf "scale=1920:1080,fps=30,format=nv12" \
         -c:v hevc_nvenc -preset p4 -tune ll \
         -g 30 -bf 0 -b:v 4M -an \
         "$dst"
}

# 4 distict camera feeds
encode_1080p30 "data/127181-738456794_30fps.mp4" "data/cams/cam1.mp4"
encode_1080p30 "data/32471-392669575_60fps.mp4"  "data/cams/cam2.mp4"
encode_1080p30 "data/highway_car.mp4"            "data/cams/cam3.mp4"
encode_1080p30 "data/highway_alot_car.mp4"       "data/cams/cam4.mp4"

# High-FPS clip for Path A (1080p @ 120 FPS, GOP=120, bf=0)
echo "[+] Encoding data/4k_120fps_30s.mp4 -> data/cams/cam_1080p120_hevc.mp4"
ffmpeg -y -hide_banner -loglevel warning \
    -hwaccel cuda -hwaccel_output_format cuda \
    -i "data/4k_120fps_30s.mp4" \
    -vf "scale_cuda=1920:1080" \
    -c:v hevc_nvenc -preset p4 -tune ll \
    -g 120 -bf 0 -b:v 8M -an \
    "data/cams/cam_1080p120_hevc.mp4"
echo "[+] Done! Clips in data/cams/:"
ls -lh data/cams/