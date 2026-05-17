import io
import numpy as np
import cv2
import onnxruntime as ort
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
import base64

app = FastAPI(title="FEM Stress Prediction & DFM Analyzer", version="1.0.0")

# Load ONNX model
# In production, ONNX Runtime runs extremely fast even on CPU.
# We no longer need PyTorch installed in this container!
try:
    ort_session = ort.InferenceSession("deployment/unet_stress.onnx")
    INPUT_NAME = ort_session.get_inputs()[0].name
    model_loaded = True
except Exception as e:
    ort_session = None
    print(f"[!] Warning: Could not load ONNX model. Error: {e}")

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Decodes image bytes and converts to 1x1x128x128 normalized numpy array."""
    # Decode image
    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    # Convert to grayscale and resize
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_LINEAR)
    # Normalize to [0, 1] and reshape to [B, C, H, W]
    img_tensor = img.astype(np.float32) / 255.0
    return np.expand_dims(np.expand_dims(img_tensor, axis=0), axis=0), img_tensor

def analyze_dfm(pred_stress_phys: np.ndarray, geometry_np: np.ndarray, yield_strength: float = 1000.0) -> dict:
    """DFM processing algorithm from Stage 5."""
    # Mask out background (assuming background is mostly white/empty space, > 0.95)
    object_mask = geometry_np < 0.95
    material_stress = pred_stress_phys[object_mask]
    
    if len(material_stress) == 0:
        return {"max_stress_MPa": 0, "hotspot_pixel_count": 0, "dfm_risk_score": 0, "risk_level": "PASS"}
        
    max_stress = float(np.max(material_stress))
    
    # Find Hotspots (> 80th percentile of stress within the object)
    percentile_80 = np.percentile(material_stress, 80)
    hotspot_mask = (pred_stress_phys > percentile_80) & object_mask
    hotspot_count = int(np.sum(hotspot_mask))
    
    # Compute DFM Score Components
    magnitude_risk = min((max_stress / yield_strength) * 100.0, 100.0)
    hotspot_density = hotspot_count / len(material_stress)
    density_risk = min((hotspot_density / 0.05) * 100.0, 100.0) # 5% coverage = 100 density risk
    
    # Blended DFM Score
    dfm_score = float(np.clip((0.7 * magnitude_risk) + (0.3 * density_risk), 0, 100))
    
    risk_level = "CRITICAL" if dfm_score > 75 else ("WARNING" if dfm_score > 40 else "PASS")
    
    return {
        "max_stress_MPa": round(max_stress, 2),
        "hotspot_pixel_count": hotspot_count,
        "dfm_risk_score": round(dfm_score, 2),
        "risk_level": risk_level
    }

@app.get("/")
def health_check():
    return {"status": "ok", "service": "FEM DFM Analyzer"}

@app.post("/predict")
async def predict_stress(
    file: UploadFile = File(...),
    stress_min: float = Form(0.0),
    stress_max: float = Form(500.0),
    yield_strength: float = Form(1000.0)
):
    """
    Accepts a geometry image and stress metadata.
    Returns the DFM analysis and the raw predicted stress heatmap (base64 encoded).
    """
    image_bytes = await file.read()
    input_tensor, geometry_np = preprocess_image(image_bytes)
    
    # 1. Run ONNX Inference
    outputs = ort_session.run(None, {INPUT_NAME: input_tensor})
    pred_normalized = outputs[0][0, 0, :, :] # Extract 128x128 heatmap
    
    # 2. Recover Physical Units
    s_range = stress_max - stress_min
    pred_phys = pred_normalized * s_range + stress_min
    
    # 3. Analyze DFM Risks
    dfm_report = analyze_dfm(pred_phys, geometry_np, yield_strength)
    dfm_report["geometry_filename"] = file.filename
    
    # 4. Generate visual heatmap to return to client
    # Map physical stress back to 0-255 uint8 for colored image rendering
    pred_vis = np.clip((pred_normalized * 255), 0, 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(pred_vis, cv2.COLORMAP_JET)
    _, buffer = cv2.imencode('.png', heatmap_colored)
    heatmap_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return JSONResponse({
        "status": "success",
        "dfm_analysis": dfm_report,
        "heatmap_base64": heatmap_base64
    })
