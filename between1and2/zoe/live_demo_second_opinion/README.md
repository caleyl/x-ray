# Second Opinion: live demo

The 18 single-illness specialists (DenseNet-121 + metadata head) exported to ONNX and quantised to int8 (~8 MB each), running fully in the browser with onnxruntime-web. No server, no data leaves the computer.

**Models.** The 18 specialists were trained by Carolina; they are not included here. Export them with `tools/export.py` and `tools/quant.py` and place the `.onnx` files in a `models/` folder.

**Open it:** browsers block local model files, so start a small server in this folder and open the page:
```bash
python3 -m http.server 8765
# then open http://localhost:8765
```
`cases/` holds test-split example X-rays (NIH / CheXpert). Strict mode uses each specialist's best-accuracy threshold, sensitive mode the balanced threshold.

`tools/`: `export.py` (PyTorch → ONNX), `quant.py` (int8 weight-only), `parity.py` (int8 vs fp32 check: max probability difference 0.046).
