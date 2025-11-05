import cv2
import time
import os
import shutil
import threading
import numpy as np
import torch
import ImagePreprocessing as IP

from queue import Queue
from MetricDepthModel import MetricDepthModel
from DepthUtils import DepthAligner
from torchvision import transforms


# ----- Config -----
cam_IP = "192.168.100.185"          # Replace with your IPv4 address in your IP Webcam app
PORT = 8080
URL = f"http://{cam_IP}:{PORT}/video"  
WIN_NAME = "IPcamera"
INIT_W, INIT_H = 480, 640   

# --- Load model & aligner ---
encoder = 'vitb'  # 'vits', 'vitb', 'vitl'
dataset = 'hypersim' # 'hypersim' for indoor model, 'vkitti' for outdoor model
max_depth = 20 # 20 for indoor model, 80 for outdoor model

depth_model = MetricDepthModel(encoder=encoder, dataset=dataset, max_depth=max_depth)  # 'vits', 'vitb', 'vitl'
normalize = transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)

# ----- Init window -----
cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN_NAME, INIT_W, INIT_H)

# ----- Global Variables -----
frames = []
depth_maps = []
aligned_maps = []

capturing = False
capture_thread = None
last_frame = None
depth_thread = None

processing_queue = Queue(maxsize=50000)

global cap
cap = cv2.VideoCapture(URL, cv2.CAP_FFMPEG)
if not cap.isOpened():
    print("Can't stream.")
    raise SystemExit

def fit_into_window(img, win_w, win_h):
    h, w = img.shape[:2]
    if win_w <= 0 or win_h <= 0 or h == 0 or w == 0:
        return img
    scale = min(win_w / w, win_h / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # letterbox để không méo ảnh
    canvas = np.zeros((win_h, win_w, 3), dtype=np.uint8)
    y0 = (win_h - new_h) // 2
    x0 = (win_w - new_w) // 2
    canvas[y0:y0+new_h, x0:x0+new_w] = resized
    return canvas

def stream_step():
    global last_frame
    ret, frame = cap.read()
    if not ret or frame is None:
        return None

    # Update last_frame
    last_frame = frame.copy()

    _, _, win_w, win_h = cv2.getWindowImageRect(WIN_NAME)
    shown = fit_into_window(frame, win_w, win_h)
    return shown

def process_and_infer(img_bgr):
    # Resize 640x480 -> 518x518
    img_pre = IP.preprocess(img_bgr)
    letterbox_img, meta = IP.letterbox_keep_ratio(img_pre, target=518)

    # BGR → RGB → Tensor
    img_rgb = cv2.cvtColor(letterbox_img, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(img_rgb).float() / 255.0  # HWC [0,1]
    tensor = tensor.permute(2, 0, 1)  # CHW
    tensor = normalize(tensor).unsqueeze(0)

    # Suy luận độ sâu
    depth_sq = depth_model.infer(tensor)

    # Resize 518x518 -> 640x480
    depth_restored = IP.undo_letterbox(depth_sq, meta)

    return depth_restored

def depth_processing_worker():
    global capturing, ref_depth
    frame_folder = "f_rgb"
    aligned_folder = "f_depth"
    
    for folder in [frame_folder, aligned_folder]:
        if os.path.exists(folder):
            shutil.rmtree(folder)

    os.makedirs(frame_folder)
    os.makedirs(aligned_folder)

    frame_count = 0
    print("[INFO] Depth processing worker started...")
    
    while capturing or not processing_queue.empty():
        try:
            # Wait 0.1s if queue empty (timeout)
            frame_data = processing_queue.get(timeout=0.1) 
            rgb_frame = frame_data['frame']
            
            # --- Depth inference ---
            depth_ = process_and_infer(rgb_frame)
            
            # --- convert depth to jpg image
            depth = (depth_ * 5280).astype(np.uint16) 

            depth, mask = IP.depth_discontinuity_filter(depth)
            
            # --- Save file ---
            rgb_path = os.path.join(frame_folder, f"{frame_count}.png")
            cv2.imwrite(rgb_path, rgb_frame)
            
            depth_path = os.path.join(aligned_folder, f"{frame_count}.png")
            cv2.imwrite(depth_path, depth)

            frames.append(rgb_frame)
            depth_maps.append(depth)

            print(f"[Saved by Worker] Frame {frame_count:04d} (Queue size: {processing_queue.qsize()})")
            frame_count += 1
            processing_queue.task_done()
            
        except:
            time.sleep(0.1)

    print("[INFO] Depth processing worker stopped.")

def capture_frame(desired_fps=30):
    global capturing, last_frame, depth_thread 

    frame_delay = 1.0 / desired_fps

    if depth_thread is None or not depth_thread.is_alive():
        depth_thread = threading.Thread(
            target=depth_processing_worker, daemon=True
        )
        depth_thread.start()

    print("[INFO] Capture started... (press SPACE again to stop)")
    while capturing:
        if last_frame is not None and not processing_queue.full():
            processing_queue.put({'frame': last_frame.copy()})
        time.sleep(frame_delay) 
        
    print("[INFO] Capture stopped.")
    
    if depth_thread and depth_thread.is_alive():
        processing_queue.join()