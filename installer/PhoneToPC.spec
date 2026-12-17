# py -3.12 -m PyInstaller installer/PhoneToPC.spec   (build_exe.bat does it all)
import os
S = os.path.join(SPECPATH, "..", "server")
a = Analysis(
    [os.path.join(S, "app.py")], pathex=[S],
    # Never add paired.json or settings.json: they hold this PC's keys.
    datas=[(os.path.join(S, f), ".") for f in ("yolov8s.onnx", "sky.onnx", "plate_model.onnx", "plate_ocr.onnx",
                                               "pose.onnx", "items.onnx", "face.onnx", "face_shapes.onnx", "hand.onnx",
                                               "plate_ocr.LICENSE.txt", "sign_find.onnx", "sign_read.onnx")] + [
                                                   (os.path.join(S, d), d) for d in ("art", "signs")],
    # Only needed to export models; they would add 1 GB.
    excludes=["torch", "torchvision", "ultralytics", "matplotlib", "pandas", "scipy", "onnx", "sympy",
              "IPython", "pytest", "polars"])
a.binaries = [b for b in a.binaries if "opencv_videoio_ffmpeg" not in b[0]]
pyz = PYZ(a.pure)
splash = Splash(os.path.join(SPECPATH, "splash.png"), binaries=a.binaries, datas=a.datas, always_on_top=False)
exe = EXE(pyz, a.scripts, splash, exclude_binaries=True, name="PhoneToPC", console=False,
          icon=os.path.join(S, "art", "icon.ico"), upx=False)
COLLECT(exe, a.binaries, a.datas, splash.binaries, name="PhoneToPC")
