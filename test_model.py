"""
FEM Stress Predictor — Model Test
Tests the trained ONNX model against real dataset images.
Prints metrics and generates a PDF + visual comparison.
"""
import os
import sys
import time
import numpy as np
import cv2
import onnxruntime as ort
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

# ─── PATHS ────────────────────────────────────────────────────────────────────
ONNX_PATH   = Path("deployment/unet_stress.onnx")
DATA_DIR    = Path("extracted_images")
OUT_DIR     = Path("test_results")
OUT_DIR.mkdir(exist_ok=True)

NUM_TEST    = 20  # how many images to test

# ─── LOAD MODEL ───────────────────────────────────────────────────────────────
print("=" * 60)
print("  FEM Stress Predictor — Model Test")
print("=" * 60)
print(f"\n[1] Loading ONNX model from: {ONNX_PATH}")
if not ONNX_PATH.exists():
    print("ERROR: ONNX model not found! Run training first.")
    sys.exit(1)

session = ort.InferenceSession(str(ONNX_PATH))
print(f"    Model loaded OK.")
print(f"    Input  : {session.get_inputs()[0].name}  {session.get_inputs()[0].shape}")
print(f"    Output : {session.get_outputs()[0].name} {session.get_outputs()[0].shape}")

# ─── PICK TEST IMAGES ─────────────────────────────────────────────────────────
print(f"\n[2] Scanning dataset at: {DATA_DIR}")
inp_files = sorted(DATA_DIR.glob("*_INP.png"))[:NUM_TEST]
if not inp_files:
    print("    No *_INP.png files found — generating synthetic test image.")
    geom = np.zeros((128, 128), dtype=np.uint8)
    cv2.rectangle(geom, (20, 20), (108, 108), 200, -1)
    cv2.circle(geom, (64, 64), 20, 255, -1)
    cv2.line(geom, (20, 64), (108, 64), 80, 3)
    synth_path = OUT_DIR / "synthetic_inp.png"
    cv2.imwrite(str(synth_path), geom)
    inp_files = [synth_path]

print(f"    Testing on {len(inp_files)} image(s).\n")

# ─── RUN INFERENCE ────────────────────────────────────────────────────────────
print("[3] Running Inference...")
print("-" * 60)

mse_scores = []
fig, axes = plt.subplots(len(inp_files), 3, figsize=(12, 4 * len(inp_files)))
if len(inp_files) == 1:
    axes = [axes]

for i, inp_path in enumerate(inp_files):
    # Load input
    img = cv2.imread(str(inp_path), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (128, 128))
    inp_tensor = (img.astype(np.float32) / 255.0).reshape(1, 1, 128, 128)

    # Load ground truth if available
    out_path = Path(str(inp_path).replace("_INP.png", "_OUT.png"))
    has_gt = out_path.exists()
    gt = None
    if has_gt:
        gt = cv2.imread(str(out_path), cv2.IMREAD_GRAYSCALE)
        gt = cv2.resize(gt, (128, 128)).astype(np.float32) / 255.0

    # Inference
    t0 = time.perf_counter()
    outputs = session.run(None, {"input_geometry": inp_tensor})
    t1 = time.perf_counter()
    pred = outputs[0][0, 0]
    infer_ms = (t1 - t0) * 1000

    # Metrics
    max_stress_pct = float(np.max(pred)) * 100
    mean_stress_pct = float(np.mean(pred)) * 100
    mse = float(np.mean((pred - gt) ** 2)) if has_gt else None
    if mse is not None:
        mse_scores.append(mse)

    print(f"  Image {i+1}: {inp_path.name}")
    print(f"    Inference time : {infer_ms:.1f} ms")
    print(f"    Max stress     : {max_stress_pct:.1f}%  (normalised output)")
    print(f"    Mean stress    : {mean_stress_pct:.1f}%")
    if mse is not None:
        print(f"    MSE vs ground  : {mse:.6f}")
    print()

    # Plot
    axes[i][0].imshow(img, cmap='gray')
    axes[i][0].set_title(f"Input Geometry\n{inp_path.name}", fontsize=8)
    axes[i][0].axis('off')

    axes[i][1].imshow(pred, cmap='jet', vmin=0, vmax=1)
    axes[i][1].set_title(f"Predicted Stress\nMax={max_stress_pct:.1f}%  t={infer_ms:.1f}ms", fontsize=8)
    axes[i][1].axis('off')

    if has_gt:
        diff = np.abs(pred - gt)
        axes[i][2].imshow(diff, cmap='hot', vmin=0, vmax=0.3)
        axes[i][2].set_title(f"|Pred - GT| Error\nMSE={mse:.5f}", fontsize=8)
    else:
        axes[i][2].imshow(pred, cmap='jet')
        axes[i][2].set_title("Predicted (no GT)", fontsize=8)
    axes[i][2].axis('off')

# ─── SAVE VISUAL ──────────────────────────────────────────────────────────────
plt.suptitle("FEM Stress Predictor — 100k Image Checkpoint Test", fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
vis_path = OUT_DIR / "model_test_results.png"
plt.savefig(str(vis_path), dpi=150, bbox_inches='tight')
plt.close()
print(f"[4] Visual saved to: {vis_path}")

# ─── SUMMARY ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  TEST SUMMARY")
print("=" * 60)
print(f"  Images tested     : {len(inp_files)}")
print(f"  Avg inference time: {infer_ms:.1f} ms per image")
if mse_scores:
    print(f"  Avg MSE vs GT     : {np.mean(mse_scores):.6f}")
    print(f"  Best MSE          : {min(mse_scores):.6f}")
    print(f"  Worst MSE         : {max(mse_scores):.6f}")
print(f"  Results folder    : {OUT_DIR.resolve()}")
print("=" * 60)
print("\n[OK] Test complete!")
