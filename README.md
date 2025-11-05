# Monocular Depth-based 3D Scene Reconstruction Using Mobile Camera

This project leverages a single mobile camera to estimate depth from images and reconstruct 3D scenes. It utilizes deep learning models for monocular depth estimation and post-processing techniques to generate 3D point clouds or meshes.

## Features

- Monocular depth estimation from RGB images
- 3D scene reconstruction pipeline
- Mobile camera compatibility
- Visualization of reconstructed 3D scenes

## Requirements

- Python 3.x
- PyTorch or TensorFlow
- OpenCV
- NumPy
- Matplotlib

## Usage

1. Clone the repository:
    ```bash
    git clone https://github.com/yourusername/Monocular-Depth-Based-3D-Scene-Reconstruction-Using-Mobile-Camera.git
    ```
2. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3. Run the main script:
    ```bash
    python main.py --input your_image.jpg
    ```

## Results

Sample input and reconstructed 3D scene:

| Input Image | Depth Map | 3D Reconstruction |
|-------------|-----------|-------------------|
| ![](samples/input.jpg) | ![](samples/depth.jpg) | ![](samples/3d_scene.png) |

## References

- [Monodepth2: Monocular Depth Estimation](https://github.com/nianticlabs/monodepth2)
- [Open3D: 3D Data Processing](http://www.open3d.org/)

## License

This project is licensed under the MIT License.