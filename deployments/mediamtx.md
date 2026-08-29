# MediaMTX — RTSP ingest gateway (deployed, never vendored)

MediaMTX (MIT, <https://github.com/bluenviron/mediamtx>) is the ingest
gateway between the shore/gate cameras and this service. It is **deployed as
a separate component** — no MediaMTX code is vendored into this repository.

## Why

- Cameras (Hikvision/Dahua/Axis ONVIF) speak RTSP natively; MediaMTX
  normalizes them into stable, named, re-readable RTSP endpoints
  (`rtsp://mediamtx:8554/<camera-id>`), handles reconnects, and fans one
  camera out to multiple consumers (live ops view + CV service) without
  doubling camera bandwidth.
- MIT license — safe for the sovereign on-prem deployment.

## Deployment

- Docker: `bluenviron/mediamtx:1.11-ffmpeg` (see `docker-compose.yml`).
- Bare metal: download the pinned release binary from the MediaMTX GitHub
  releases page; verify the release checksum; run under systemd with a
  dedicated user.
- Config: start from `deployments/mediamtx.yml`. One path per camera;
  enable `source: publisher` for push cameras or set `source:
  rtsp://user:pass@camera/...` for pull.
- Ports: 8554/RTSP (service), 8189/UDP WebRTC and 8888/HLS (ops viewing),
  9997 (metrics — scrape into the platform monitoring).

## CV service side

Point `CV_CAMERAS` entries at the gateway, e.g.
`rtsp://mediamtx:8554/cam-apapa-1`. The service reads with OpenCV/FFmpeg over
TCP (`rtsp_transport;tcp` is set by the ingest module) and treats any read
failure as a camera drop: the camera is marked `degraded` and a signed
`cv.camera-health.v1` event is emitted — frames are never silently skipped.
