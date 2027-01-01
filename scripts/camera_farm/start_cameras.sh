#!/usr/bin/env bash
set -euo pipefail

MEDIAMTX="${HOME}/.local/bin/mediamtx"
PIDS=()

cleanup() {
    echo ""
    echo "[!] Stopping camera farm..."
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    echo "[+] All streams stopped."
}
trap cleanup EXIT INT TERM

echo "[+] Starting MediaMTX on rtsp://localhost:8554"
"$MEDIAMTX" configs/mediamtx.yml > /tmp/mediamtx.log 2>&1 &
PIDS+=($!)
sleep 1

for i in 1 2 3 4; do
    echo "[+] Publishing rtsp://localhost:8554/cam${i}"
    ffmpeg -hide_banner -loglevel error \
        -re -stream_loop -1 -i "data/cams/cam${i}.mp4" \
        -c copy -f rtsp -rtsp_transport tcp \
        "rtsp://localhost:8554/cam${i}" &
    PIDS+=($!)
done

echo "[+] 4 cameras live (cam1..cam4). Press Ctrl+C to stop."
wait