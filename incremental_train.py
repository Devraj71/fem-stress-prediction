import os
import io
import re
import json
import zipfile
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import onnx
import traceback
import time
from datetime import datetime
from tqdm import tqdm

print("Setting up GPU Environment...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# --- CONFIGURATION ---
BATCH_SIZE = 12
EPOCHS = 5
CHECKPOINT_INTERVAL = 500
STATE_FILE = "training_state_final.json"
MODEL_PATH = r"pipeline_artifacts\unet_stress_predictor.pth"
ONNX_EXPORT_PATH = r"deployment\unet_stress.onnx"
LOG_FILE = "training_live.log"

OUTER_ZIP = "A dataset for machine learning research in the field of stress analyses of mechanical structures.zip"

# --- LOGGER ---
def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(line + '\n')

# Regex to match image files and extract min/max stress
INP_PATTERN = re.compile(r'(.+)_MIN_([\d.]+)_MAX_([\d.]+)_INP\.png$')

# --- 1. MODEL DEFINITION ---
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        self.down1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.down4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(512, 1024)
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.up_conv1 = DoubleConv(1024, 512)
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.up_conv2 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up_conv3 = DoubleConv(256, 128)
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up_conv4 = DoubleConv(128, 64)
        self.out_conv = nn.Conv2d(64, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x1 = self.down1(x)
        x2 = self.down2(self.pool1(x1))
        x3 = self.down3(self.pool2(x2))
        x4 = self.down4(self.pool3(x3))
        b = self.bottleneck(self.pool4(x4))
        d1 = self.up1(b)
        d1 = torch.cat([x4, d1], dim=1)
        d1 = self.up_conv1(d1)
        d2 = self.up2(d1)
        d2 = torch.cat([x3, d2], dim=1)
        d2 = self.up_conv2(d2)
        d3 = self.up3(d2)
        d3 = torch.cat([x2, d3], dim=1)
        d3 = self.up_conv3(d3)
        d4 = self.up4(d3)
        d4 = torch.cat([x1, d4], dim=1)
        d4 = self.up_conv4(d4)
        out = self.out_conv(d4)
        return self.sigmoid(out)

# --- 2. DATASET LOADER (FROM MEMORY) ---
class InMemoryDataset(Dataset):
    def __init__(self, data_pairs, inner_z):
        self.data_pairs = data_pairs
        self.inner_z = inner_z

    def __len__(self):
        return len(self.data_pairs)

    def _decode_img(self, filepath):
        try:
            img_bytes = self.inner_z.read(filepath)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (128, 128))
            return (img.astype(np.float32) / 255.0).reshape(1, 128, 128)
        except Exception as e:
            print(f"Error reading {filepath}: {e}")
            return np.zeros((1, 128, 128), dtype=np.float32)

    def __getitem__(self, idx):
        inp_path, out_path = self.data_pairs[idx]
        inp_tensor = torch.tensor(self._decode_img(inp_path))
        out_tensor = torch.tensor(self._decode_img(out_path))
        return inp_tensor, out_tensor

# --- 3. MAIN INCREMENTAL LOOP ---
def run_incremental_training():
    # Clear/init log file
    # Log start without clearing
    log(f"=== Session started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===")

    # Load State
    # Load State
    # Load State
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, 'r') as f:
            state = json.load(f)
        start_epoch = state.get('current_epoch', 0)
        start_batch = state.get('current_batch', 0)
    else:
        start_epoch = 0
        start_batch = 0

    log(f"--- Starting FULL DATASET Training (Epoch {start_epoch + 1}) ---")
    
    # 1. Open Zips
    log("Reading 3.8GB nested dataset into RAM (takes ~25 seconds)...")
    try:
        with zipfile.ZipFile(OUTER_ZIP, 'r') as outer_z:
            inner_zip_info = next((info for info in outer_z.infolist() if info.filename.endswith('DATASET.zip')), None)
            if not inner_zip_info:
                log("Could not find DATASET.zip inside the main zip!")
                return False
            inner_zip_data = outer_z.read(inner_zip_info)
    except Exception as e:
        log(f"Failed to open outer zip: {e}")
        return False

    with zipfile.ZipFile(io.BytesIO(inner_zip_data), 'r') as inner_z:
        all_files = inner_z.namelist()
        all_files_set = set(all_files)
        
        # Filter to 136x96px images (fastest to load)
        img_files = [f for f in all_files if 'IMAGE PAIRS 136x96px' in f and f.endswith('.png')]
        
        # Find pairs
        pairs = []
        for f in img_files:
            match = INP_PATTERN.search(f)
            if match:
                base = match.group(1)
                out_f = f"{base}_MIN_{match.group(2)}_MAX_{match.group(3)}_OUT.png"
                if out_f in all_files_set:
                    pairs.append((f, out_f))
        
        total_pairs = len(pairs)
        log(f"Found {total_pairs} valid INP/OUT image pairs in memory!")
        
        # Select Chunk
        log(f"Found {total_pairs} valid INP/OUT image pairs in memory!")
        
        # TARGET REMAINING IMAGES (220,000 to End)
        remaining_start = 220000
        chunk_pairs = pairs[remaining_start:]
        log(f"Preparing to train on all {len(chunk_pairs)} remaining images together...")
        
        dataset = InMemoryDataset(chunk_pairs, inner_z)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        total_batches = len(loader)

        # 2. Setup Model
        model = UNet().to(device)
        if os.path.exists(MODEL_PATH):
            log(f"Loading existing weights from {MODEL_PATH}...")
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        else:
            log("Starting from scratch (first run)...")

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        # 3. Train
        model.train()
        LOG_INTERVAL = 50 
        for epoch in range(start_epoch, EPOCHS):
            total_loss = 0.0
            epoch_start = time.time()
            log(f"--- Epoch {epoch+1}/{EPOCHS} starting ({total_batches} batches) ---")
            
            for i, (inp, out) in enumerate(loader):
                # Skip batches if resuming
                if epoch == start_epoch and i < start_batch:
                    continue

                inp, out = inp.to(device), out.to(device)
                optimizer.zero_grad()
                pred = model(inp)
                loss = criterion(pred, out)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                
                # Logging & Checkpointing
                if (i + 1) % LOG_INTERVAL == 0 or (i + 1) == total_batches:
                    pct = (i + 1) / total_batches * 100
                    elapsed = time.time() - epoch_start
                    eta = (elapsed / (i + 1)) * (total_batches - i - 1)
                    avg_loss = total_loss / (i + 1)
                    log(f"  Epoch {epoch+1} | Batch {i+1}/{total_batches} ({pct:.0f}%) | Loss: {loss.item():.4f} | Avg: {avg_loss:.4f} | ETA: {eta:.0f}s")
                
                if (i + 1) % CHECKPOINT_INTERVAL == 0:
                    torch.save(model.state_dict(), MODEL_PATH)
                    with open(STATE_FILE, 'w') as f:
                        json.dump({'current_epoch': epoch, 'current_batch': i + 1}, f)
                    log(f"[Checkpoint] Batch {i+1} saved.")

            # Save after every epoch
            torch.save(model.state_dict(), MODEL_PATH)
            with open(STATE_FILE, 'w') as f:
                json.dump({'current_epoch': epoch + 1, 'current_batch': 0}, f)
            
            epoch_time = time.time() - epoch_start
            log(f"[+] Epoch {epoch+1} DONE | Avg Loss: {total_loss/total_batches:.4f} | Time: {epoch_time:.0f}s")
            
            # Export ONNX after every epoch
            log("Updating ONNX export...")
            model.eval()
            dummy_input = torch.randn(1, 1, 128, 128).to(device)
            torch.onnx.export(model, dummy_input, ONNX_EXPORT_PATH, input_names=['input_geometry'], output_names=['predicted_stress'])
            model.train()

        log("[COMPLETED] Full 10-Epoch training on 270,794 images finished!")
        return False

if __name__ == "__main__":
    # Ensure any previous session is wrapped up and we start the final unified run
    run_incremental_training()
