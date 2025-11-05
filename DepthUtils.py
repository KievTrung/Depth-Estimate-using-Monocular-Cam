import numpy as np

class DepthAligner:
    def __init__(self, alpha=0.9):
        # Previous scale and shift values used for temporal smoothing
        self.prev_scale = None
        self.prev_shift = None
        self.alpha = alpha  # Smoothing factor (0–1): closer to 1 = smoother but slower updates

    def normalize(self, depth):
        depth = np.nan_to_num(depth)    # Replace NaN or invalid values with 0
        dmin, dmax = np.percentile(depth, [1, 99])
        if dmax - dmin < 1e-6:
            return np.zeros_like(depth)
        return np.clip((depth - dmin) / (dmax - dmin), 0, 1)

    def align_scale(self, depth, ref_depth):
        # Flatten both depth maps for easier computation
        d1 = depth.flatten()
        d2 = ref_depth.flatten()
        mask = (d1 > 0) & (d2 > 0)  # Create a mask to exclude invalid (zero) depth values
        if np.sum(mask) == 0:
            return depth

        # Linear regression to find best scale (s) and shift (t)
        # that aligns current depth to the reference frame
        A = np.vstack([d1[mask], np.ones_like(d1[mask])]).T
        s, t = np.linalg.lstsq(A, d2[mask], rcond=None)[0]  

        # Temporal smoothing of scale and shift using exponential moving average
        if self.prev_scale is not None:
            s = self.alpha * self.prev_scale + (1 - self.alpha) * s
            t = self.alpha * self.prev_shift + (1 - self.alpha) * t

        self.prev_scale, self.prev_shift = s, t # Store the current scale and shift for the next frame
        aligned = s * depth + t # Apply alignment and normalize again to [0, 1]
        return self.normalize(aligned)

