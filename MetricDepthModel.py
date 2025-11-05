import torch
import cv2
import numpy as np
from torchvision import transforms
import sys, os

sys.path.append("D:\\test\\slam\\orb_slam2_dense\\Monocular-Depth-Based-3D-Scene-Reconstruction-Using-Mobile-Camera\\Depth-Anything-V2")

from metric_depth.depth_anything_v2.dpt import DepthAnythingV2 


model_configs = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
}


class MetricDepthModel:
    def __init__(self, encoder='vitb', dataset='hypersim', max_depth=20, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Using device: {self.device}")

        self.model = DepthAnythingV2(**{**model_configs[encoder], 'max_depth': max_depth})
        checkpoint = torch.load(f'checkpoints/depth_anything_v2_metric_{dataset}_{encoder}.pth', map_location='cpu')
        self.model.load_state_dict(checkpoint)
        self.model.to(self.device)
        self.model.eval()


    def infer(self, input_tensor: torch.Tensor) -> np.ndarray:
        input_tensor = input_tensor.to(self.device)
        with torch.no_grad():
            depth = self.model(input_tensor).squeeze().cpu().numpy().astype(np.float32)
        return depth
