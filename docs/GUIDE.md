# PhoneToPC – technical guide

For people who run PhoneToPC from source or want to know how it works. To just use it, see the
[README](../README.md). The models are not in the repository: download `models.zip` from the
[newest release](https://github.com/jeaxwdd/PhoneToPC/releases/latest) and unpack it into `server/`.

Ultra-low-latency object detection over **Tailscale** using **raw UDP**.
Android (CameraX, 60 FPS) → PC (YOLOv8n on the GPU + motion tracker) → Android
(smooth, tracked boxes). No port forwarding, no WebSocket, no HTTP.

Total time: about 15 minutes.

---

## Connecting without Tailscale (default)

1. Install `PhoneToPC-Setup.exe` on the PC and open PhoneToPC (or start `run_server.bat`): the
   window shows a code.
2. Type the code in the Android app once. After that the app connects by itself every
   time it is opened, also from mobile data. The code only changes with
   Settings > Connection on the PC. Another PC's code: Settings > Advanced on the phone.

The phone and PC swap addresses through ntfy.sh (encrypted), then video and boxes
travel directly between them, AES-256-GCM encrypted. Design: `server/pairing.py`.
Typing an IP (Tailscale / LAN) still works. `--no-pair` turns the feature off.
`%LOCALAPPDATA%\PhoneToPC\paired.json` holds the keys: do not share it. If a carrier or router blocks
direct connections the app says so; there is no relay server.

### Shutting the PC down from the phone

Set a password once on the PC: Settings > Shut down PC (change or remove it there at any time). On a
paired phone: Settings > Shut down PC, type it; the PC checks it, answers, and Windows shuts down after
30 seconds (`shutdown /a` on the PC stops it). Works from anywhere, as long as PhoneToPC is running and
online. The PC keeps only a salted PBKDF2 hash; five wrong tries lock the function for 15 minutes.

## The PC app as an installer

`build_exe.bat` makes `installer/out/PhoneToPC-Setup.exe` (PyInstaller + Inno Setup). It installs
for the current user without administrator rights and needs no Python; updates and uninstalling keep
the code, the paired phones and the settings (`%LOCALAPPDATA%\PhoneToPC`, also the `log.txt`).
The file is not signed: Windows may show "Windows protected your PC" > More info > Run anyway.

Pictures: "Teal LED panel" by Adi Goldstein, Unsplash License
(<https://unsplash.com/photos/teal-led-panel-EUsVwEOsblE>).

## How it works in one picture

```
ANDROID                                      PC
CameraX 640x480, 60 FPS                      YOLOv8n ONNX (DirectML / CUDA)
  -> H.264 (older PC app: JPEG)   --UDP-->   receiver -> reassembly (zero-queue)
  -> 1300-byte chunks                        vision   -> detect + de-duplicate
                                             tracker  -> velocity + smoothing
Smooth overlay at 60 Hz         <--UDP--    stream   -> predicted boxes
  one clean box per object
```

The PC streams where every object is **on one exact camera frame**. The phone keeps small
grey copies of its last frames, finds the same pixels again in the picture that is on the
screen right now and draws the box there (`BoxFollower.kt`), so a box moves exactly as far
as its object does, however much the phone shakes.

---

## PART 0 – What you need

- A Windows 10/11 PC (Linux is supported too; steps in brackets).
- An Android 8.0+ phone (API 26+).
- Python 3.9–3.12 on the PC (3.12 is recommended).
- Android Studio (to build the APK) **or** your own Gradle setup.
- Both devices on the **same Wi-Fi** (best case) or anywhere with internet.

---

## PART 1 – PC Setup

### 1.1 Install Tailscale

1. Open <https://tailscale.com/download/windows> and install it. 
2. Sign in (Google/Microsoft/GitHub). The tray icon must say **Connected**.
3. On Linux: `curl -fsSL https://tailscale.com/install.sh | sh` then `sudo tailscale up`.

### 1.2 Find the PC's Tailscale IPv4

```powershell
tailscale ip -4
# 100.64.0.10        <-- the address you type on the phone
```

If `tailscale` is not on PATH: `"C:\Program Files\Tailscale\tailscale.exe" ip -4`.

### 1.3 Allow UDP port 9999 through Windows Firewall

A firewall prompt appears the first time `python.exe` sends/receives. If you missed it,
add the rule now (run PowerShell **as Administrator**):

```powershell
New-NetFirewallRule -DisplayName "PhoneToPC UDP 9999" -Direction Inbound `
  -Protocol UDP -LocalPort 9999 -Action Allow -Profile Private
```

Tailscale's interface is usually treated as _Private_; Domain profile also works.
No router/port-forwarding change is needed – Tailscale is peer-to-peer.

### 1.4 Install the Python dependencies

```powershell
cd PhoneToPC\server
py -3.12 -m pip install --upgrade pip
py -3.12 -m pip install -r requirements.txt
```

`requirements.txt` installs `onnxruntime-directml` on Windows plus `ultralytics`,
`opencv-python`, `numpy` and `PyTurboJPEG`. Check the GPU provider:

```powershell
py -3.12 -c "import onnxruntime as o; print(o.get_available_providers())"
```

It must print `DmlExecutionProvider` (Windows) or `CUDAExecutionProvider` (Linux).
If only `CPUExecutionProvider` appears:

```powershell
py -3.12 -m pip install --user --force-reinstall onnxruntime-directml
```

**CPU vs GPU matters:** YOLOv8n @416 needs ~35 ms per frame on a CPU (≈28
frames/s) but ~10-12 ms on a GPU (≈55 frames/s). The box stream is 120 Hz in both
cases, so motion is always smooth; the GPU raises the *detection* rate.

### 1.5 Create the model (one time)

```powershell
py -3.12 -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx', imgsz=416)"
```

This downloads `yolov8n.pt` (~6 MB) and writes `yolov8n.onnx` next to it.
If you skip this step, `server.py` exports the model automatically on first start.

### 1.6 Start the server

```powershell
cd PhoneToPC\server
py -3.12 server.py --provider dml --no-preview
```

Expected output:

```
[vision] ONNX input=[1, 3, 416, 416] output=[1, 84, 3549] anchors=3549 size=416
[vision] channel order: BGR (indistinguishable on a grayscale frame; stock YOLOv8 exports expect BGR)
[jpeg] decoder: opencv.imdecode
[udp] listening on 0.0.0.0 (Tailscale + LAN):9999
[tailscale] this PC is reachable at 100.64.0.10 -> enter that IP on the phone
[track] velocity-aware tracking on, streaming at 120 Hz
```

Once the phone is connected:

```
[100.64.0.20] YOLO 55.4/s | infer 11.2 ms | dec 0.3 ms | e2e 17.0/24.0 ms |
                stream 120 Hz | tracks 4 (4 moving) | 12.1 KB | drop 0 | headroom 6.9 ms
```

### 1.7 Quick self-test (works without a phone)

In a **second** PowerShell window:

```powershell
cd PhoneToPC\server
py -3.12 tools\fake_client.py --host 127.0.0.1 --port 9999
```

It sends synthetic 416x312 frames at 60 FPS and prints the reply rate and
round-trip time. Add `--loss 0.05` to simulate 5% packet loss.

---

## PART 2 – Android Setup

### 2.1 Install Tailscale on the phone

1. Play Store → **Tailscale** → Install.
2. Open it and sign in **with the same account as the PC**.
3. Turn the VPN switch **on**. The device list must show both the phone and the PC.

### 2.2 Build and install the app

1. Open the `android` folder in **Android Studio** (File → Open).
2. Wait for Gradle sync, then **Run ▶** on the phone (USB debugging) or
   **Build → Build APK(s)** and copy `app\build\outputs\apk\debug\app-debug.apk`.
3. Command line alternative (needs JDK 17 or 21, set `JAVA_HOME` to it; Gradle rejects 25):

```powershell
cd android
.\gradlew.bat assembleDebug
adb install -r app\build\outputs\apk\debug\app-debug.apk
```

### 2.3 Connect

1. Start the app. The **setup panel** asks for the PC's Tailscale IP.
2. Type the IP (from 1.2). The port is fixed at `9999` (read-only).
3. Tap **Connect & Start 60 FPS Stream**, then **Allow** for the camera.
4. The HUD turns green: **Connected**, FPS, latency, loss, object count.

The IP is saved in `SharedPreferences`, so the next launch is a single tap.
**Settings** re-opens the panel; **Disconnect** stops the stream and the camera.

**Test view** (optional checkbox): plays a synthetic road scene through the real
encode → UDP → detection → tracking pipeline, so box motion can be checked without
pointing the phone at traffic.

---

## What you should see

- **One box per vehicle / person.** Detections that cover the same object (a
  "person" over a "bicycle", a bus that is also a truck) are merged on the PC, so
  an object is never boxed twice.
- **Motion that stays glued to the object.** The box is measured on the shown picture, not
  predicted from a speed.
- **Stopped or moving.** Every vehicle's label says it (amber dot = stopped, green = moving).
  The PC compares the vehicle with the road at its wheels (`motion.py`), so a parked car stays
  "stopped" while you drive past it. No word = not enough detail to tell (dark road, very small
  or just appeared). A far car coming straight at a standing camera can read "stopped" for its
  first second or so, until the box has visibly grown.
- **Simple look:** one hairline rectangle with small corner ticks in the class colour and one
  label chip. People are green, vehicles white, animals amber. Traffic lights get a
  square-cornered frame in the colour of the lit lamp with its name on top (grey = colour not
  readable, e.g. seen from behind).
- **Vehicle ahead:** its box turns red and a short text appears when it is too close (about
  5 m) or the gap closes fast, e.g. because it brakes (less than 2.5 s to contact, 4 s when
  already near). Only vehicles in the middle of the picture count, so aim the phone straight
  ahead. Distances are estimates from one camera: an aid, not a safety system. Thresholds:
  `CLOSE_M`, `CLOSING_S` in `server/tracking.py`.
- **Person or animal in front:** the box turns red and a text appears when someone stands or steps
  right in front of the car (1.4 m to either side of the middle): within 2 s of driving, at least
  6 m; 15 m when the speed is unknown. People on the pavement, on a motorcycle or inside a vehicle
  do not count, and Walk mode turns it off. Children look farther away than they are. An aid, not
  a safety system. Thresholds: `LIVING_*`, `PATH_M` in `server/tracking.py`.
- **Airplanes and helicopters:** light-blue box, counted with the vehicles. The main model finds
  what flies, a second one (`server/sky.onnx`, made by `tools/export_sky.py`) confirms it and tells
  the two apart; it runs on every 5th frame and while a name is not sure yet. Aircraft that are
  only a dot, or only a contrail, are not found.
- **Distance and speed:** small numbers inside each vehicle's box, e.g. `16 m  ~52 km/h`. The
  distance comes from the usual size of that vehicle type and the phone's lens, so expect
  20-25 % error. Speed needs the camera's own speed: without GPS the PC measures it from the
  road surface (`server/road.py`, shown with `~`; it needs a visible road and vehicles ahead).
- **Video button (red dot on the picture):** records to the gallery (Movies/PhoneToPC) with the boxes drawn in,
  1080p at the camera's rate (30), no sound. Press again to stop; leaving the app also stops and saves. The screen
  cannot be turned meanwhile. A lost connection to the PC does not end the video.
- **GPS button:** uses the phone's measured speed instead, which makes the vehicle speeds more
  accurate. The location stays on the phone.
- **Walk button:** for use on foot. The camera counts as standing, and the vehicle-ahead warning
  and GPS are off. The PC window does not know about this mode and may still draw a red box.
- **Analysis button:** people only, as long as it is lit; vehicles, plates and warnings are off and come
  back at the next press. Everyone gets body lines, the nearest three also the face's outline, the hands
  and a card: what is in the hand (phone, cup, bottle, bag, book...), what is worn (glasses, hat, helmet,
  backpack...), posture, direction, smile / open mouth / closed eyes / gaze, hand sign, colour of the
  clothes and distance. Needs a face of about 50 pixels for the expression, and a few looks before a
  thing is named. It does not recognise who somebody is and does not guess age, sex or feelings.
  PC: `server/people.py`, models made by `tools/export_people.py`, check: `tests/test_people.py`.
- **Traffic signs:** Turkish, European and US signs get a blue box, their name and a clear picture of the
  sign beside them; the PC window lists the last ones. The speed limit that holds stays in the lower left
  corner of the picture. With GPS on, "over the speed limit" appears and the sign gets a red ring when the
  measured speed is higher. The limit is dropped at an end sign, on entering a motorway, or after five
  minutes without a new sign. The phone cannot know that you turned into another road, that a sign is meant
  for lorries or an exit lane only, or a limit that has no sign. An aid: the sign at the road counts, not the
  app. US signs mean mph; the European look means mph when the phone's network is British.
  PC: `server/signs.py`; names `tools/sign_names.txt` (then `tools/gen_signs.py`); training `tools/sign_training`.
- **Night mode (moon button on the picture):** the camera may take fewer (at least 15 a second), longer and
  brighter pictures: that helps most. A picture that is still nearly black is cleaned and brightened on the
  phone before it is compressed, and the PC raises its contrast for the detector.
- **Upright or sideways:** the app follows the phone, or a fixed direction from Settings.
  Sideways the picture fills the screen and detection is better (wider view). Upright the
  whole 3:4 picture stands above the panel; the arrow hides the panel and enlarges the
  picture. A tap on the picture hides every control.
- **Aspect-correct preview:** every frame is cropped to what the phone shows, so a box can
  never drift from its object, whatever the screen's shape.

---

## Data use

Measured on a phone with a 960-wide picture, sideways:

| | before (JPEG) | now (H.264) |
|---|---|---|
| still picture | 8.2 GB an hour | about 0.3 GB an hour |
| street videos | about 9 GB an hour (calculated) | 0.6 to 0.8 GB an hour; a motorway from the air, the hardest one, 3.3 |

- The phone's encoder chip sends only what changed (`VideoEncoder.kt`). The bit rate follows the scene so
  that the compression stays at quantiser 24: there the PC finds the same objects as in quality 60 JPEGs
  (F1 88.9 against 88.8 over three street videos, against the uncompressed pictures).
- The PC says how many pictures a second it gets done; the phone does not send more than a quarter above that.
- One spare packet per eight restores a lost one (`server/video.py`). If more is lost, the PC asks for a
  complete picture.
- The boxes of a picture are sent twice, not 120 times a second.
- An older PC app, or one without `av`, still gets JPEGs.

## What the numbers on screen mean

| HUD field       | Meaning                                                     |
| --------------- | ----------------------------------------------------------- |
| `FPS`           | Box stream packets arriving per second (≈120)               |
| `xxx ms`        | Round trip: phone sends a frame → the boxes for it arrive   |
| `loss x%`       | Frames that produced no reply (network loss / saturation)   |
| `N obj`         | Objects currently tracked                                   |
| `capture x fps` | Frames the phone encoded and sent per second                |
| `xx KB`         | Size of the last picture sent                               |
| `enc x ms`      | Time the phone spent on YUV→grey→JPEG for that frame        |

Server console, once connected:

```
[100.64.0.20] YOLO 55.4/s | infer 11.2 ms | dec 0.3 ms | e2e 17.0/24.0 ms |
                stream 120 Hz | tracks 4 (4 moving) | 12.1 KB | drop 0 | headroom 6.9 ms
```

---

## Tuning for a locked 60 FPS

| Knob                                  | Where                                  | Effect                                                     |
| ------------------------------------- | -------------------------------------- | ---------------------------------------------------------- |
| `--provider dml` / `cuda`             | `server.py`                            | GPU inference: 3-4x more detections per second             |
| `--stream-hz 60`                      | `server.py`                            | Half the reply traffic (still smooth)                      |
| `--no-track`                          | `server.py`                            | Raw detections only (debugging)                            |
| `--imgsz 320` + model exported at 320 | server + `YOLO(...).export(imgsz=320)` | ~40% less GPU/CPU work; boxes slightly coarser             |
| `--no-preview`                        | `server.py`                            | Removes the server window (a few ms on weak machines)      |
| `TARGET_FPS` / resolution             | `MainActivity.kt`                      | 640x480 → 1280x720 if the sensor has no 60 Hz 480p mode    |
| JPEG quality 45                       | `FrameEncoder(... jpegQuality)`        | 40 = ~20% smaller frames, 55 = sharper but more chunks     |
| `--box-threshold 0.35`                | `server.py`                            | Raise to 0.45 to reduce flicker on noisy scenes            |

---

## Troubleshooting

| Symptom                                      | Cause / fix                                                                  |
| -------------------------------------------- | ---------------------------------------------------------------------------- |
| HUD says **No reply**                        | `server.py` not running, wrong IP/port, or firewall rule missing (1.3)       |
| `infer` 30-40 ms, low `YOLO x/s`             | CPU inference: install `onnxruntime-directml`, use `--provider dml`          |
| Boxes offset from the objects                | Preview and overlay must fill the same `CameraSurfaceHost`                 |
| Two boxes on one object                      | Restart the server (de-duplication lives in `tracking.py`)                   |
| 16 KB page-size warning (Android 15+)        | Old build; CameraX 1.4.2 is 16 KB-aligned                                   |
| `port out of range`                          | Old build; the port field is fixed at 9999 since 1.0                         |
| Windows firewall prompt was dismissed        | Re-add the rule in step 1.3                                                  |
| Very low FPS, `infer` around 40–60 ms        | Running on CPU: install `onnxruntime-directml`, use `--provider dml`         |
| FPS stuck at 30, `capture 30 fps`            | The sensor has no 60 Hz mode at 640x480: use 1280x720 analysis or accept 30  |
| Boxes look offset / rotated                  | Device reports a non-multiple-of-90 orientation; check logcat `FrameEncoder` |
| Phone gets hot / throttles                   | Split work: lower analysis resolution or raise `jpegQuality` compression     |
| `libturbojpeg not found`                     | Harmless (OpenCV 5 dropped it); `cv2.imdecode` is used instead               |
| Only works on the same Wi-Fi                 | Tailscale is used for NAT traversal only; check `tailscale status` both ends |

Android logs: `adb logcat -s UdpClient FrameEncoder MainActivity`.

---

## Security note

The UDP port accepts packets from any interface. On a laptop that moves between
networks, bind it to the Tailscale address so only your tailnet can reach it:

```powershell
py -3.12 server.py --host 100.64.0.10
```

Use Tailscale ACLs if other people share your tailnet.
