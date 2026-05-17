# 💎 CogniFab Design Optimizer Pro

An industrial-grade, AI-powered 2D Von Mises Stress Prediction and Generative Design lightweighting engine. This application allows engineers to upload 2D CAD profiles or blueprint sheets (PDF/Images), instantly predict stress maps using a deep-learning UNet model (trained on 270k image pairs), evaluate safety factors, perform automated generative material pruning, and download DFM-optimized CAD geometry.

---

## 🚀 Quick Start Guide

### 1. Prerequisites & Installation
Ensure you have Python 3.9+ installed. In your terminal, navigate to this folder and install the dependencies:

```bash
pip install -r requirements.txt
```

### 2. Run the Application
Start the Streamlit dashboard locally:

```bash
streamlit run streamlit_app.py
```

The app will automatically open in your default browser at `http://localhost:8501`.

---

## 📦 How to Push to GitHub (Handling Large Model Files)

The UNet model file (`unet_stress.onnx` is **~124 MB**). GitHub restricts individual file uploads to **100 MB** by default. To upload this repository successfully, you should use **Git LFS (Large File Storage)**.

Follow these simple steps in your terminal inside this folder:

### Step 1: Initialize Git
```bash
git init
```

### Step 2: Set up Git LFS (Recommended)
If you don't have Git LFS installed on your system, download it from [git-lfs.github.com](https://git-lfs.github.com/) or install it via package manager:
- **Windows (Winget):** `winget install github.gitlfs`
- **Mac (Homebrew):** `brew install git-lfs`

Then run:
```bash
# Set up Git LFS for your user account
git lfs install

# Track the large ONNX files
git lfs track "*.onnx"
git lfs track "*.onnx.data"

# Ensure the tracking file is added
git add .gitattributes
```

### Step 3: Add and Commit Files
```bash
git add .
git commit -m "Initial commit: CogniFab Streamlit App with ONNX Model"
```

### Step 4: Link and Push to GitHub
Create a new, empty repository on GitHub (do **not** initialize it with a README or `.gitignore` since they are already here), then run:

```bash
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

---

## 🛠️ Folder Architecture

```directory
fem-stress-deployment/
├── streamlit_app.py            # Streamlit Dashboard UI & Application Logic
├── requirements.txt            # Python Dependencies
├── unet_stress.onnx            # Deep Learning U-Net Model (124 MB)
├── unet_stress.onnx.data       # Model weights data (124 MB)
├── training_state_final.json   # Saved model state and validation loss metrics
└── README.md                   # Setup and Git guide (this file)
```

---

## 🌟 Premium Features
- **Obsidian Engineering Theme:** Sleek, glassmorphic UI tailored for engineers and designers.
- **Blueprint Preprocessor (Drafting Mode):** Automatically cleans thin annotations, dimension lines, and noise from architectural drafting drawings using OpenCV.
- **Generative Design Lightweighting:** Simulates structural stress under load and iteratively prunes low-load pixels to produce organic, structurally efficient designs.
- **DFM Optimization & Recommendations:** Automatically yields safety factor warnings and metallurgical analysis recommendations based on material selections (Titanium, Steel, Aluminum, Carbon Fiber, Inconel).

---
*Created with 💎 CogniFab Advanced Manufacturing Technology & AI Integration*
