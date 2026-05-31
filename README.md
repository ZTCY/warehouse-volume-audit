# MASt3R-Reconstruction-with-DINO-Background-Filter-and-Voxelization

<p align="center">
  <img src="assets/demo_tsdf_volume.png" alt="Demo" width="600"/>
</p>

<p align="center">
  <a href="https://github.com/ZTCY/MASt3R-Reconstruction-with-DINO-Background-Filter-and-Voxelization/stargazers"><img src="https://img.shields.io/github/stars/ZTCY/MASt3R-Reconstruction-with-DINO-Background-Filter-and-Voxelization?style=social" alt="Stars"></a>
  <img src="https://img.shields.io/badge/Python-3.11+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-orange.svg" alt="License">
  <img src="https://img.shields.io/badge/GPU-CUDA%2012.1+-green.svg" alt="CUDA">
  <a href="https://github.com/naver/MASt3R"><img src="https://img.shields.io/badge/Based%20on-MASt3R-blueviolet.svg" alt="Based on MASt3R"></a>
</p>

---

## 📖 Overview

This project is a fork of [MASt3R](https://github.com/naver/mast3r) that adds **DINO-based background filtering**, **point cloud denoising (RANSAC + SOR)**, and **voxelization-based volume estimation** to the 3D reconstruction pipeline.

Built on top of [DUSt3R](https://github.com/naver/dust3r), it enables fast, learning-based 3D reconstruction from unconstrained image sets, with semantic-aware background removal, geometry denoising, and volume calculation capabilities.

### ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🔍 **3D Reconstruction** | Fast feed-forward 3D scene reconstruction from multi-view images using MASt3R |
| 🎯 **DINO Background Filtering** | Semantic-aware background removal using Grounding DINO + SAM |
| 🧹 **Point Cloud Denoising** | RANSAC ground plane removal + SOR (Statistical Outlier Removal) for clean geometry |
| 📦 **Volume Estimation** | Voxelization-based volume calculation from reconstructed 3D scenes |
| 🖥️ **Interactive Gradio Demo** | Web UI for easy experimentation |

---

## 📸 Demo Screenshots

<table>
  <tr>
    <td align="center"><strong>DINO + SAM 2D Mask</strong></td>
    <td align="center"><strong>3D Sparse Point Cloud</strong></td>
    <td align="center"><strong>TSDF Voxelization (Volume)</strong></td>
  </tr>
  <tr>
    <td><img src="assets/demo_dino_mask.png" width="250"/></td>
    <td><img src="assets/demo_3d_pointcloud.png" width="250"/></td>
    <td><img src="assets/demo_tsdf_volume.png" width="250"/></td>
  </tr>
</table>

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- CUDA 12.1+ (for GPU acceleration)
- Conda (recommended)

### Installation

```bash
# 1. Clone this repository
git clone https://github.com/ZTCY/MASt3R-Reconstruction-with-DINO-Background-Filter-and-Voxelization.git
cd MASt3R-Reconstruction-with-DINO-Background-Filter-and-Voxelization

# 2. Create and activate conda environment
conda create -n novasense python=3.11
conda activate novasense

# 3. Install PyTorch (with CUDA support)
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia

# 4. Install requirements
pip install -r requirements.txt
pip install -r dust3r/requirements.txt
```

<details>
<summary><strong>Optional: Install ASMK for retrieval-based matching</strong></summary>

```bash
pip install cython
git clone https://github.com/jenicek/asmk
cd asmk/cython/
cythonize *.pyx
cd ..
pip install .
cd ..
```
</details>

<details>
<summary><strong>Optional: Compile CUDA kernels for RoPE (faster runtime)</strong></summary>

```bash
cd dust3r/croco/models/curope/
python setup.py build_ext --inplace
cd ../../../../..
```
</details>

---

## 📂 Checkpoints

Download model checkpoints to the `checkpoints/` directory:

### MASt3R Model (Required)

```bash
mkdir -p checkpoints/
wget https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth -P checkpoints/
```

### Retrieval Model (Optional, for retrieval-based pairing)

```bash
wget https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_trainingfree.pth -P checkpoints/
wget https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_codebook.pkl -P checkpoints/
```

---

## 💻 Usage

### Interactive Demo (Recommended)

Run the Gradio web demo with DINO background filtering:

```bash
python mast3r/demo_dino.py --model checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
```

#### Options

| Flag | Description |
|------|-------------|
| `--model <path>` | Path to MASt3R model checkpoint |
| `--retrieval_model <path>` | Enable retrieval-based pairing (requires ASMK) |
| `--server_name 0.0.0.0` | Make accessible on local network |
| `--server_port 7860` | Change port (default: 7860) |
| `--device cuda` | Use GPU (default) or `cpu` |
| `--share` | Create a public Gradio share link |

After launching, open `http://localhost:7860` in your browser.

### Demo Workflow

1. Upload multiple images of a scene
2. Adjust reconstruction settings (optional)
3. Click **"Run Reconstruction"**
4. Once reconstruction completes, adjust visualization settings
5. (Optional) Click **"Calculate Volume (Elevation Map)"** to compute and visualize volume

---

## 📁 Project Structure

```
NovaSense_3DC/
├── mast3r/              # MASt3R model, demo, volume estimator
│   ├── demo_dino.py     # Main Gradio demo with DINO filtering
│   ├── volume_estimator.py  # Volume estimation (remove_floor_ransac)
│   └── model.py         # AsymmetricMASt3R model
├── dust3r/             # DUSt3R submodule (3D reconstruction core)
├── checkpoints/         # Model weights (gitignored)
├── assets/              # Demo screenshots
├── requirements.txt     # Python dependencies
├── LICENSE             # License file
└── README.md           # This file
```

---

## 📄 License

This project is a modified version of [MASt3R](https://github.com/naver/mast3r) by Naver Corporation.

- **Original MASt3R code**: Licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial use only)
- **NovaSense 3DC modifications**: Also released under CC BY-NC-SA 4.0, compatible with the original license

See [LICENSE](LICENSE) for the full license text.

---

## 🙏 Acknowledgments

This project is built on top of [MASt3R](https://github.com/naver/mast3r) and [DUSt3R](https://github.com/naver/dust3r) by Naver Corporation. We thank the original authors for their excellent work.

<p align="center">
  <i>If you use this work, please consider citing the original MASt3R and DUSt3R papers.</i>
</p>
