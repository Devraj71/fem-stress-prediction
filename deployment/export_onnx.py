import torch
import torch.nn as nn
from pathlib import Path

# --- Recreate U-Net Architecture ---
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
    def forward(self, x):
        return self.double_conv(x)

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

def export_model():
    print("Initializing U-Net...")
    model = UNet(1, 1)
    model.eval()

    # Define paths
    ROOT_DIR = Path('..')
    WEIGHTS_PATH = ROOT_DIR / 'pipeline_artifacts' / 'unet_stress_predictor.pth'
    ONNX_PATH = 'unet_stress.onnx'

    if not WEIGHTS_PATH.exists():
        print(f"Warning: {WEIGHTS_PATH} not found. Using random weights for export test.")
    else:
        print(f"Loading weights from {WEIGHTS_PATH}...")
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location='cpu'))

    # Create dummy input matching the expected input shape (Batch=1, Channels=1, H=128, W=128)
    dummy_input = torch.randn(1, 1, 128, 128, dtype=torch.float32)

    print(f"Exporting model to {ONNX_PATH}...")
    torch.onnx.export(
        model, 
        dummy_input, 
        ONNX_PATH, 
        export_params=True, 
        opset_version=14,
        do_constant_folding=True,
        input_names=['input_geometry'], 
        output_names=['stress_heatmap'],
        dynamic_axes={'input_geometry': {0: 'batch_size'}, 'stress_heatmap': {0: 'batch_size'}}
    )
    print("✅ ONNX export complete!")

if __name__ == '__main__':
    export_model()
