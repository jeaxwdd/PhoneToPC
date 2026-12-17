# Third-party parts of PhoneToPC

PhoneToPC is licensed under the GNU AGPL-3.0 (see `LICENSE`). Source: <https://github.com/jeaxwdd/PhoneToPC>

## Models

| File | What it is | Licence |
|---|---|---|
| `yolov8n.onnx`, `yolov8s.onnx`, `pose.onnx` | [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), COCO | AGPL-3.0 |
| `sky.onnx`, `items.onnx` | Ultralytics YOLOv8s, Open Images V7, cut down to the needed classes (`tools/`) | AGPL-3.0 |
| `plate_model.onnx` | number plate detector, YOLOv8n | AGPL-3.0 |
| `plate_ocr.onnx` | [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), `cct_s_v2_global` | MIT (`server/plate_ocr.LICENSE.txt`) |
| `face.onnx`, `face_shapes.onnx`, `hand.onnx` | Google MediaPipe landmarks, ONNX versions | Apache-2.0 |
| `sign_find.onnx` | [tinylens/traffic-sign-light-detector-small](https://huggingface.co/tinylens/traffic-sign-light-detector-small), opset changed | Apache-2.0 |
| `sign_read.onnx` | trained for PhoneToPC on sign photos from [Panoramax](https://panoramax.fr) | training photos: Etalab 2.0 / CC BY-SA 4.0 |

## Pictures and font

- Traffic sign drawings: Wikimedia Commons, CC BY-SA 4.0 and public domain. Authors: `server/signs/NOTICE.txt`.
- App and setup picture: "Teal LED panel" by Adi Goldstein, [Unsplash License](https://unsplash.com/photos/teal-led-panel-EUsVwEOsblE).
- Font of the Android app: Barlow Condensed, SIL Open Font License (`android/third_party/OFL-BarlowCondensed.txt`).
- `tests/assets/bus.jpg`: sample picture of Ultralytics.

## Scenes in the screenshots (`docs/media`)

Boxes and text were added by PhoneToPC; the pictures were cropped.

- Park with dogs: "Professional dog walker in Tokyo" by Nesnad, Wikimedia Commons, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- Cattle on the road: "Cattle drive in Oregon", Bureau of Land Management Oregon and Washington, public domain
- Cows on the prairie: "Cows in Saskatchewan" by taylorandayumi, Wikimedia Commons, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)
- Parked car: Citroën C5 by Kadir9311, Wikimedia Commons, CC0
- Highway in the USA: slinky309 on Panoramax, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

The screenshots made from CC BY-SA pictures are available under CC BY-SA 4.0 too.

## Libraries

Windows: ONNX Runtime (MIT), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), PyAV (BSD-3-Clause) with FFmpeg and x264
(LGPL / GPL), cryptography (Apache-2.0 / BSD-3-Clause), Python (PSF), Tcl/Tk, PyInstaller (GPL with exception).
Android: AndroidX, CameraX and Material Components (Apache-2.0), Kotlin (Apache-2.0).
