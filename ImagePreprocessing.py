import cv2
import numpy as np
from typing import Dict, Tuple


def auto_white_balance_gray_world(img_bgr: np.ndarray) -> np.ndarray:
    img = img_bgr.astype(np.float32)

    mean_b, mean_g, mean_r = img[..., 0].mean(), img[..., 1].mean(), img[..., 2].mean()
    mean_gray = (mean_b + mean_g + mean_r) / 3.0 + 1e-6

    img[..., 0] *= mean_gray / (mean_b + 1e-6)
    img[..., 1] *= mean_gray / (mean_g + 1e-6)
    img[..., 2] *= mean_gray / (mean_r + 1e-6)

    return np.clip(img, 0, 255).astype(np.uint8)


def denoise_bilateral(img_bgr: np.ndarray,
                      d: int = 5,
                      sigma_color: float = 50,
                      sigma_space: float = 50) -> np.ndarray:
    return cv2.bilateralFilter(img_bgr, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def clahe_on_l(img_bgr: np.ndarray,
               clip_limit: float = 2.0,
               tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)
    L, A, B = cv2.split(lab)
    L2 = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size).apply(L)
    return cv2.cvtColor(cv2.merge([L2, A, B]), cv2.COLOR_Lab2BGR)


def preprocess(img_bgr: np.ndarray) -> np.ndarray:
    img = denoise_bilateral(img_bgr)
    img = auto_white_balance_gray_world(img)
    img = clahe_on_l(img)
    return img


def letterbox_keep_ratio(img_bgr: np.ndarray, target: int = 518) -> Tuple[np.ndarray, Dict]:
    h, w = img_bgr.shape[:2]
    scale = min(target / h, target / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target, target, 3), dtype=resized.dtype)
    top = (target - nh) // 2
    left = (target - nw) // 2
    canvas[top:top+nh, left:left+nw] = resized
    return canvas, {"orig_wh": (w, h), "scaled_wh": (nw, nh), "pad": (left, top)}


def undo_letterbox(depth_square: np.ndarray, meta: Dict) -> np.ndarray:
    left, top = meta["pad"]
    nw, nh = meta["scaled_wh"]
    w0, h0 = meta["orig_wh"]
    cropped = depth_square[top:top+nh, left:left+nw]
    return cv2.resize(cropped, (w0, h0), interpolation=cv2.INTER_CUBIC)


def depth_discontinuity_filter(depth_map, max_depth_diff_ratio=0.05):
    """
    Method 4: Depth Discontinuity Filter
    Removes pixels where depth difference with neighbors exceeds threshold
    This is particularly effective for flying pixels at object boundaries
    
    Args:
        depth_map: Input depth map
        max_depth_diff_ratio: Maximum allowed depth difference ratio with neighbors
                                (e.g., 0.1 means 10% difference is allowed)
    """
    depth_float = depth_map.astype(np.float32)
    valid_mask = depth_float > 0
    
    # Create output mask
    mask = valid_mask.copy()
    
    if not np.any(valid_mask):
        return depth_map.copy(), mask
    
    # Define neighbor offsets (8-connected)
    neighbor_offsets = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]
    
    h, w = depth_float.shape
    
    # For each pixel, check depth discontinuity with neighbors
    for dy, dx in neighbor_offsets:
        # Shift depth map
        shifted = np.roll(np.roll(depth_float, dy, axis=0), dx, axis=1)
        shifted_valid = np.roll(np.roll(valid_mask, dy, axis=0), dx, axis=1)
        
        # Calculate depth difference ratio
        both_valid = valid_mask & shifted_valid
        depth_diff = np.abs(depth_float - shifted)
        
        # Calculate relative difference (normalized by minimum depth)
        min_depth = np.minimum(depth_float, shifted)
        min_depth[min_depth == 0] = 1  # Avoid division by zero
        depth_diff_ratio = depth_diff / min_depth
        
        # Mark pixels with large discontinuities
        discontinuity = both_valid & (depth_diff_ratio > max_depth_diff_ratio)
        mask[discontinuity] = False
    
    # Apply mask
    depth_masked = depth_map.copy()
    depth_masked[~mask] = 0
    
    return depth_masked, mask