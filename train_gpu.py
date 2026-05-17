import os, re, json, math, random
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import CosineAnnealingLR

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {DEVICE}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')

# --- 1. DATA PARSING ---
print("\n--- 1. Parsing Dataset ---")
DATA_ROOT = Path('extracted_images')

INP_PATTERN = re.compile(r'(.+)_MIN_([\d.]+)_MAX_([\d.]+)_INP\.png$')
import itertools
# Use only a tiny subset (e.g., 500 images) to train quickly on the laptop GPU
SUBSET_SIZE = 500
all_inp = list(itertools.islice(DATA_ROOT.glob('*_INP.png'), SUBSET_SIZE))
print(f'Found {len(all_inp)} input images. We will use a subset for local training to save time.')

pairs = []
for inp_path in all_inp:
    m = INP_PATTERN.match(inp_path.name)
    if not m: continue
    uid, stress_min, stress_max = m.group(1), float(m.group(2)), float(m.group(3))
    
    out_path = DATA_ROOT / f"{uid}_MIN_{stress_min}_MAX_{stress_max}_OUT.png"
    if out_path.exists():
        pairs.append({
            'uid': uid, 'inp': str(inp_path), 'out': str(out_path),
            'stress_min': stress_min, 'stress_max': stress_max
        })

print(f"Successfully matched {len(pairs)} INP/OUT pairs.")

train_val_pairs, test_pairs = train_test_split(pairs, test_size=0.1, random_state=SEED)
train_pairs, val_pairs = train_test_split(train_val_pairs, test_size=0.15, random_state=SEED)

class FEMStressDataset(Dataset):
    def __init__(self, pairs, img_size=128, augment=False):
        self.pairs = pairs
        self.img_size = img_size
        self.augment = augment

    def __len__(self): return len(self.pairs)

    def _load_gray(self, path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)

    def __getitem__(self, idx):
        p = self.pairs[idx]
        inp = self._load_gray(p['inp'])
        out = self._load_gray(p['out'])
        
        if self.augment:
            if random.random() > 0.5:
                inp = TF.hflip(inp)
                out = TF.hflip(out)
            if random.random() > 0.5:
                inp = TF.vflip(inp)
                out = TF.vflip(out)
        return inp, out

# RTX 3050 Ti has 4GB VRAM. Batch size 4 is safe.
BATCH_SIZE = 4
train_loader = DataLoader(FEMStressDataset(train_pairs, augment=True), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(FEMStressDataset(val_pairs), batch_size=BATCH_SIZE, shuffle=False)

# --- 2. U-NET ARCHITECTURE ---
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

# --- 3. TRAINING LOOP ---
print("\n--- 3. Starting U-Net Training ---")
model = UNet(1, 1).to(DEVICE)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

EPOCHS = 5
for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    for inps, outs in train_loader:
        inps, outs = inps.to(DEVICE), outs.to(DEVICE)
        optimizer.zero_grad()
        preds = model(inps)
        loss = criterion(preds, outs)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * inps.size(0)
    
    val_loss = 0.0
    model.eval()
    with torch.no_grad():
        for inps, outs in val_loader:
            inps, outs = inps.to(DEVICE), outs.to(DEVICE)
            preds = model(inps)
            val_loss += criterion(preds, outs).item() * inps.size(0)
            
    print(f"Epoch {epoch}/{EPOCHS} | Train MSE: {train_loss/len(train_pairs):.4f} | Val MSE: {val_loss/len(val_pairs):.4f}")

# --- 4. EXPORT AND SAVE ---
print("\n--- 4. Saving Artifacts ---")
SAVE_DIR = Path('pipeline_artifacts')
SAVE_DIR.mkdir(exist_ok=True)

model_path = SAVE_DIR / 'unet_stress_predictor.pth'
torch.save(model.state_dict(), model_path)
print(f"Saved PyTorch weights to {model_path}")

print("Exporting real trained ONNX model...")
dummy_input = torch.randn(1, 1, 128, 128, dtype=torch.float32).to(DEVICE)
onnx_path = Path('deployment') / 'unet_stress.onnx'
torch.onnx.export(
    model, dummy_input, str(onnx_path), 
    export_params=True, opset_version=14, do_constant_folding=True,
    input_names=['input_geometry'], output_names=['stress_heatmap'],
    dynamic_axes={'input_geometry': {0: 'batch_size'}, 'stress_heatmap': {0: 'batch_size'}}
)
print(f"✅ Exported real ONNX model to {onnx_path}!")
