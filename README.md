# 🚀 CogniFab Design Optimizer & High-Precision FEM Stress Predictor

[![Deep Learning](https://img.shields.io/badge/Model-PyTorch%20UNet-EE4C2C?style=for-the-badge&logo=pytorch)](https://pytorch.org/)
[![Dashboard](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit)](https://streamlit.io/)
[![Deployment](https://img.shields.io/badge/Deployment-FastAPI%20%26%20Docker-009688?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)

An industrial-grade, end-to-end Deep Learning engineering pipeline designed to predict 2D von Mises stress fields under mechanical loads and boundary conditions in real-time. Powering the **CogniFab Design Optimizer**, this repository replaces slow conventional Finite Element Method (FEM) solvers with a sub-second neural network approximation, integrating real-time CAD optimization, automated DFM (Design for Manufacturing) analysis, and premium PDF engineering reports.

---

## 🌟 Key Features

*   **Sub-Second FEM Stress Prediction**: Predicts von Mises stress fields instantly using an optimized PyTorch UNet model trained on the SimuStruct dataset.
*   **Vibrant Interactive Dashboard**: Built with Streamlit, enabling users to upload structures, adjust load parameters, run real-time stress simulations, and perform generative lightweighting.
*   **Generative AI Lightweighting Engine**: Automated CAD structure optimization by removing material from low-stress regions while ensuring safety factor compliance.
*   **Automated DFM Engineering Reports**: Generates professional-grade PDF engineering reports detailing safety factors, peak stresses, and manufacturing viability risks.
*   **Production-Ready Backend**: FastAPI wrapper and ONNX runtime integration for high-throughput, low-latency API inference, containerized with Docker.
*   **Robust Training Infrastructure**: GPU-accelerated incremental training scripts capable of processing large-scale datasets batch by batch.

---

## 📂 Project Structure

```bash
├── deployment/                 # Production backend & FastAPI service
│   ├── app.py                  # FastAPI inference API
│   ├── frontend.py             # Advanced GUI dashboard code
│   ├── generate_pdf_report.py  # Automated DFM PDF generation utility
│   ├── export_onnx.py          # PyTorch to ONNX model converter
│   └── Dockerfile              # Containerization recipe
├── fem-stress-deployment/      # Dedicated Streamlit web deployment directory
│   ├── streamlit_app.py        # Streamlit web app front-facing dashboard
│   └── README.md               # Streamlit deployment documentation
├── SimuStruct/                 # Dataset processing utilities
│   ├── utils.py                # Dataset parsers & visualizers
│   ├── simustruct_description  # Detailed dataset documentation (DOCX)
│   └── demo_read_plot_simustruct.ipynb # Jupyter exploration notebook
├── test_results/               # Model performance evaluations
│   └── model_test_results.png  # Ground truth vs. Neural Network prediction comparison
├── train_gpu.py                # GPU-accelerated deep learning training pipeline
├── incremental_train.py        # Large-scale batch-by-batch model training script
├── test_model.py               # Precision evaluation and test-set visualization script
├── .gitignore                  # Optimized Git exclusion list (excludes datasets/models)
└── README.md                   # Main workspace documentation (this file)
```

---

## ⚙️ Setup and Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Devraj71/fem-stress-prediction.git
cd fem-stress-prediction
```

### 2. Configure Virtual Environment & Install Dependencies
```bash
# Create a local virtual environment
python -m venv local_env

# Activate the environment (Windows)
local_env\Scripts\activate

# Install requirements
pip install -r deployment/requirements.txt
```

### 3. Run the Streamlit Dashboard
```bash
streamlit run fem-stress-deployment/streamlit_app.py
```

### 4. Run the FastAPI Backend
```bash
uvicorn deployment.app:app --reload --port 8000
```

---

## ⚠️ Important Note on Large Files & Datasets

To comply with GitHub's **100MB file limit** and ensure lightweight version control, large datasets and model weights are ignored in Git (`.gitignore`):
*   **Datasets ignored**: `A dataset for machine learning research...zip` (7.5GB), raw unzipped datasets, and `extracted_images/` directories.
*   **Model Weights ignored**: PyTorch checkpoints (`pipeline_artifacts/*.pth`) and ONNX runtimes (`deployment/*.onnx`, `fem-stress-deployment/*.onnx`) which average ~124MB each.

### 📥 Restoring Model Weights
To run local inference:
1. Download the pre-trained weights (`unet_stress.onnx`, `unet_stress.onnx.data`, and `unet_stress_predictor.pth`) from the **[Latest GitHub Release](https://github.com/Devraj71/fem-stress-prediction/releases/latest)**.
2. Place the `unet_stress.onnx` and `unet_stress.onnx.data` files into both the `deployment/` and `fem-stress-deployment/` directories prior to starting the web servers.
3. Place the `unet_stress_predictor.pth` file inside `pipeline_artifacts/` if you wish to run the incremental training scripts.

---

## 📊 Model Evaluation Results
Below is a comparison of Ground Truth FEM simulation vs. our Deep Learning Stress Predictor output, showing high-fidelity stress distribution matching under sub-second inference:

![Model Test Results](test_results/model_test_results.png)
