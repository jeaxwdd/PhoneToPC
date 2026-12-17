How `server/sign_read.onnx` and `server/signs/*.png` were made. Kept for the day the reader needs more
signs; these are the working scripts as they were run, not part of the program. Data folder:
`C:/sign_training/levha` (downloaded again by `pano_indir.py` and `svg_indir.py`). Run from this folder.

1. `esle.py` - the list of signs and how Panoramax tags map to them
2. `pano_indir.py`, `hazirla.py` - real sign photos; `svg_indir.py`, `ciz.py` (`tr2.py`, `ek.py`) - drawings and icons
3. `egit2.py <minutes> <name>` - training (`veri.py` makes the batches; needs torch, torch-directml for the GPU)
4. `aktar.py <name>` - writes `server/sign_read.onnx`
5. `uctan.py` - measures the whole chain on street photos

The order of the classes in `esle.py` and `server/signs/signs.json` must stay the same.
