# PhoneToPC – system overview

Ultra-low-latency object detection with **raw UDP** (no WebSocket, no HTTP) over a
**Tailscale** network: the Android phone streams 60 FPS camera frames to the PC,
YOLOv8 runs on the PC's GPU, a velocity-aware tracker turns detections into moving
tracks, and the PC streams those tracks back at 120 Hz so the phone can draw boxes
that stay glued to vehicles and people.

```
     ANDROID (Kotlin)                              PC (Python)
 ┌───────────────────────────┐               ┌───────────────────────────────────────┐
 │ CameraX 640x480, 60 FPS   │               │ Socket thread                         │
 │ YUV -> 416x312 greyscale  │  UDP 9999     │  recvfrom -> reassemble -> frame slot │
 │ JPEG q45 (11-30 KB)       │ ────────────► │                                       │
 │ 1300-byte chunks          │               │ Vision thread                         │
 │ [id u32|i u16|n u16|data] │               │  frame -> decode -> YOLOv8n (ONNX)    │
 │                           │  120 Hz       │  -> class-agnostic de-duplication     │
 │ OverlayView: interpolated │ ◄──────────── │  -> tracker (velocity + smoothing)    │
 │ one box per object        │               │                                       │
 │ [id u32|seq u32|N x 7 f32]│               │ Stream thread -> sendto(sender)       │
 └───────────────────────────┘               └───────────────────────────────────────┘
               ▲                                            ▲
               └──────────── Tailscale 100.x.y.z ───────────┘
                         (same account, no port forwarding)
```

## Why boxes look attached to the objects

1. **Prediction, not playback.** Each track keeps a velocity in normalised
   units/second. When the stream thread sends a packet at time `t`, every box is
   placed at `centre + velocity * (t - last_measurement)`, i.e. where the object is
   _now_, not where it was when its frame arrived.
2. **120 Hz stream, 60 Hz draw.** The phone eases every box towards the newest
   packet with a ~18 ms time constant. Network jitter of ±10 ms is invisible.
3. **Stable track ids.** The screen only draws ids: one id → one object → one box.
   Ids survive occlusion for 0.45 s (coasting), then the box disappears.
4. **One detection per object.** Duplicate detections that cover the same object
   (person over bicycle, bus that is also a truck) are merged on the PC by
   class-agnostic overlap (IoU > 0.55 or ≥ 80% containment) before tracking.
5. **One geometry.** The preview, the test surface and the overlay all fill one
   rectangle (`CameraSurfaceHost`) and the encoder crops every frame to its shape, so
   normalised coordinates map 1:1 onto the view, upright and sideways.

## Zero-Queue, latest-frame-only

| Path                     | Rule                                                            |
| ------------------------ | --------------------------------------------------------------- |
| Phone → PC (chunks)      | Incomplete frame is dropped the moment a newer frame id arrives |
| Phone → PC (frames)      | `LatestSlot`: a slow inference never delays a newer frame       |
| PC (inference → stream)  | The stream thread reads the newest result; nothing is queued    |
| Phone (camera → encoder) | Encoder always takes the newest frame, closes the older ones    |
| Phone (draw)             | Packets with `seq <= lastSeq` are ignored                       |

Nothing ever waits for a previous frame, so latency stays constant instead of
growing into a backlog.

## Wire format

**Frame chunk** (phone → PC), network byte order, max 1300 bytes per datagram:

| Offset | Size | Field        |
| ------ | ---- | ------------ |
| 0      | 4    | frame_id     |
| 4      | 2    | chunk_index  |
| 6      | 2    | total_chunks |
| 8      | …    | JPEG payload |

Chunk 0 starts with `FF D8`; a frame id far behind the newest delivered one is
recognised as a restarted client stream (new source port, idle gap, or a gap of
more than 300 ids).

**Box stream packet** (PC → phone), network byte order, one datagram each:

| Offset | Size  | Field                                                                            |
| ------ | ----- | -------------------------------------------------------------------------------- |
| 0      | 4     | frame_id (the frame these tracks come from)                                      |
| 4      | 4     | stream_seq (wraps; the phone keeps a monotonic view)                             |
| 8      | 28\*N | per box: x1, y1, x2, y2, confidence, class_id, meta - all float32 |

- Boxes are normalised 0..1 over the upright frame as sent (the visible crop).
- `meta = flags * 65536 + track_id` (exact in float32, which is exact for every
  integer below 2^24). Flags: `1` = estimated (no measurement this frame),
  `2` = paired (another track very close), `64`/`128` = vehicle ahead too close / closing fast.
- After the boxes, optionally 2 bytes: the camera's own speed in cm/s, measured from the road.
  Older apps ignore them.
- Max 50 boxes (1410 bytes) so a packet never fragments; `N = 0` is a heartbeat.

## Folder layout

```
server/server.py             PC server: socket + vision + 120 Hz stream threads
server/tracking.py           velocity-aware tracker + duplicate suppression
server/app.py                entry point of the installed PhoneToPC.exe (log file, single start)
server/paths.py              where keys and settings live (%LOCALAPPDATA%\PhoneToPC)
installer/                   PyInstaller spec, Inno Setup script, pictures
server/sky.onnx              names airplanes / helicopters (class 4 / 80; tools/export_sky.py)
server/road.py               the camera's own speed from the road surface (no GPS)
server/requirements.txt
server/yolov8n.onnx          416 export (auto-exported if missing)
server/tools/fake_client.py  synthetic phone, exercises the full UDP path
android/                     Android Studio project
  .../MainActivity.kt        setup panel, HUD, CameraX 60 FPS binding
  .../UdpClient.kt           chunking, stream parsing, reconnect-safe statistics
  .../FrameEncoder.kt        YUV -> 416x312 grey JPEG, newest-frame queue
  .../FrameIndexMaps.kt      pure rotation/scale index math (JVM-tested)
  .../PreviewGeometry.kt     fill-center transform shared by preview and overlay
  .../CameraSurfaceHost.kt   the preview/overlay rectangle and its shape
  .../OverlayView.kt         one clean box + label per track, interpolated
  .../VehicleRange.kt        metres and km/h of a vehicle from its box (JVM-tested)
tests/                       protocol, tracker, endpoint and JVM checks
docs/ARCHITECTURE.md         this file
docs/GUIDE.md                running from source, tuning, troubleshooting
```

## Configuration cheat-sheet

| Goal                        | Command                                          |
| --------------------------- | ------------------------------------------------ |
| Default run                 | `py -3.12 server.py`                             |
| GPU inference (Windows)     | `py -3.12 server.py --provider dml`              |
| Force CPU                   | `py -3.12 server.py --provider cpu`              |
| Half the reply traffic      | `py -3.12 server.py --stream-hz 60`              |
| Raw detections (no tracker) | `py -3.12 server.py --no-track`                  |
| Smaller/faster model        | `py -3.12 server.py --weights yolov8n_320.onnx`  |
| Test without a model        | `py -3.12 server.py --engine mock`               |
| Test without a phone        | `py -3.12 tools/fake_client.py --host 100.x.y.z` |
| Lowest latency (no window)  | `py -3.12 server.py --no-preview`                |
