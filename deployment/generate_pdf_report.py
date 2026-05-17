import os
import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path
from fpdf import FPDF
import matplotlib.pyplot as plt

# 1. Paths and setup
ONNX_PATH = "unet_stress.onnx"
OUTPUT_PDF = "DFM_Analysis_Report.pdf"

print("Loading ONNX Model...")
session = ort.InferenceSession(ONNX_PATH)

# 2. Pick a real test image from the extracted dataset
test_img_path = Path(r"..\extracted_images")
input_files = list(test_img_path.glob("*_INP.png"))

if not input_files:
    print("No real test images found. Generating a dummy one...")
    geom = np.ones((128, 128), dtype=np.uint8) * 255
    cv2.rectangle(geom, (30, 30), (98, 98), 100, -1)
    cv2.circle(geom, (64, 64), 15, 255, -1)
    cv2.imwrite("test_geom.png", geom)
    test_file = "test_geom.png"
else:
    test_file = str(input_files[0])
    print(f"Using real test image: {test_file}")

# 3. Load and Preprocess Imagego
img = cv2.imread(test_file, cv2.IMREAD_GRAYSCALE)
img_resized = cv2.resize(img, (128, 128))
inp_tensor = (img_resized.astype(np.float32) / 255.0).reshape(1, 1, 128, 128)

# 4. Run Inference
print("Predicting Stress Heatmap...")
outputs = session.run(None, {"input_geometry": inp_tensor})
stress_pred = outputs[0][0, 0] # Shape: (128, 128)

# 5. DFM Analysis Logic (Re-used from the API)
material_yield_strength = 1000.0  # MPa
max_stress = float(np.max(stress_pred) * 1500) # Pseudo-scaling
threshold = np.percentile(stress_pred[stress_pred > 0.05], 80) * 1500
hotspots = np.sum((stress_pred * 1500) > threshold)

risk_score = min(100, (max_stress / material_yield_strength) * 50 + (hotspots / 16384) * 500)
if risk_score > 75:
    risk_level = "CRITICAL"
elif risk_score > 40:
    risk_level = "WARNING"
else:
    risk_level = "PASS"

# 6. Save visualizations for the PDF
cv2.imwrite("report_geom.png", img_resized)

plt.figure(figsize=(4, 4))
plt.imshow(stress_pred, cmap='jet')
plt.axis('off')
plt.tight_layout()
plt.savefig("report_heatmap.png", bbox_inches='tight', pad_inches=0)
plt.close()

# 7. Generate PDF Report using fpdf2
print("Generating PDF Report...")
class PDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'CogniFab DFM Analysis Report', border=0, ln=1, align='C')
        self.ln(10)

pdf = PDF()
pdf.add_page()
pdf.set_font('Arial', '', 12)

# Intro
pdf.cell(0, 10, 'Automated Finite Element Analysis (AI-Predicted)', ln=1)
pdf.set_font('Arial', 'B', 12)
pdf.cell(0, 10, f'Overall Risk Level: {risk_level} (Score: {risk_score:.1f}/100)', ln=1)
pdf.ln(5)

# Metrics
pdf.set_font('Arial', '', 12)
pdf.cell(0, 10, f'Max von Mises Stress: {max_stress:.1f} MPa', ln=1)
pdf.cell(0, 10, f'Material Yield Strength: {material_yield_strength} MPa', ln=1)
pdf.cell(0, 10, f'Hotspot Area (High Stress Concentration): {hotspots} pixels', ln=1)
pdf.ln(10)

# Images
pdf.set_font('Arial', 'B', 12)
pdf.cell(90, 10, 'Original Geometry', align='C')
pdf.cell(90, 10, 'Predicted Stress Heatmap', align='C', ln=1)

pdf.image("report_geom.png", x=15, y=pdf.get_y(), w=80)
pdf.image("report_heatmap.png", x=105, y=pdf.get_y(), w=80)
pdf.ln(90)

# Recommendation
pdf.set_font('Arial', 'B', 12)
pdf.cell(0, 10, 'Engineering Recommendation:', ln=1)
pdf.set_font('Arial', '', 12)

if risk_level == "CRITICAL":
    rec = "The predicted stress significantly exceeds safety thresholds. Geometry redesign is mandatory to increase the fillet radii or add material around the high-stress hotspots."
elif risk_level == "WARNING":
    rec = "Stress concentrations are present but within borderline limits. Consider reinforcing the highlighted regions (red/orange) before final manufacturing."
else:
    rec = "The structure is sound. Stress distribution is well within the material yield limits. Ready for manufacturing."

pdf.multi_cell(0, 10, rec)

pdf.output(OUTPUT_PDF)
print(f"✅ Successfully generated PDF report: {OUTPUT_PDF}")

# Clean up temp images
os.remove("report_geom.png")
os.remove("report_heatmap.png")
