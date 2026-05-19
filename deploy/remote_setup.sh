#!/bin/bash
# PulsePPG Remote Server Setup Script
# Target: Ubuntu 22.04, Python 3.10, CUDA 11.8, RTX 4090 24GB, 16 vCPU

set -e

echo "=== PulsePPG Remote Setup ==="

# 1. Create conda environment
echo "Creating conda environment..."
conda create -n pulseppg python=3.10 -y
conda activate pulseppg

# 2. Install PyTorch with CUDA 11.8
echo "Installing PyTorch with CUDA 11.8..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 3. Install other dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# 4. Install pulseppg package
echo "Installing pulseppg package..."
pip install -e .

# 5. Create data directories
echo "Creating data directories..."
mkdir -p /root/autodl-tmp/our_data/train
mkdir -p /root/autodl-tmp/our_data/val
mkdir -p /root/autodl-tmp/our_data/test

echo "=== Setup Complete ==="
echo "Next steps:"
echo "1. Copy your data to /root/autodl-tmp/our_data/ (train/val/test subdirs)"
echo "2. Copy MotifDist checkpoint to pulseppg/experiments/out/motifdist/checkpoint_best.pkl"
echo "3. Run training: python run_exp.py -c pulseppg --train_only"
