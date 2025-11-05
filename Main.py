import threading
import mmap 
import struct
import shutil
import sys
import os

if __name__ == "__main__":

    project_directory = "D:\\test\\slam\\orb_slam2_dense\\"
    python_module_path = project_directory + "Monocular-Depth-Based-3D-Scene-Reconstruction-Using-Mobile-Camera\\"
    rgb_path = python_module_path + "f_rgb"
    depth_path = python_module_path + "f_depth"

    if os.path.exists(rgb_path) and os.path.exists(rgb_path):
        confirm = input(f"Overwriting rgbd images folder? (y/n): ").lower()
        if confirm == "y":
            shutil.rmtree(rgb_path)
            print(f"Folder '{rgb_path}' has been deleted.")
            shutil.rmtree(depth_path)
            print(f"Folder '{depth_path}' has been deleted.")
        else:
            print("Deletion canceled.")
            sys.exit()

    import CameraStreaming as CS
    running = False
    window = "IPcamera"
    while True:
        shown = CS.stream_step()
        if shown is None:
            continue

        CS.cv2.imshow(window, shown)
        key = CS.cv2.waitKey(1) & 0xFF

        if key == 32:  # Space -> start/stop capture
            CS.capturing = False if CS.capturing else True
            
        if CS.capturing and not running:
            CS.capture_thread = threading.Thread(
				target=CS.capture_frame, args=(30,), daemon=True
			)
            CS.capture_thread.start()

            running = True

        elif running and not CS.capturing:
            CS.cv2.destroyWindow(window)

            if CS.capture_thread and CS.capture_thread.is_alive():
                CS.capture_thread.join() 
			
            if CS.depth_thread and CS.depth_thread.is_alive():
                CS.depth_thread.join()
				
            print("Out of loop...")
            break

    print("Start SLAM subprocess ...")

    import subprocess

    subprocess.run([
        project_directory + "RGBD\\rgbd_tum.exe",
        project_directory + "Vocabulary\\ORBvoc.bin",
        project_directory + "RGBD\\TUM2.yaml",
        python_module_path
    ])

