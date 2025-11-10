# Quick Start Guide

## 🚀 Quick Setup (5 minutes)

### Step 1: Install Dependencies

```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install torch torchvision
pip install -r requirements.txt
```

### Step 2: Organize Dataset

```bash
# Split dataset into train/valid (80/20)
python organize_dataset.py
```

### Step 3: Train Model

```bash
# Train YOLOv8 Nano for 40 epochs
python train_model.py
```

### Step 4: Test Detection

```bash
# Test on webcam
python detect_video.py --source 0

# Test on video file
python detect_video.py --source test.mp4
```

### Step 5: Test Tracking (Optional)

```bash
# Track drones with unique IDs
python track_video.py --source 0
```

## 📋 Checklist

- [ ] Python 3.10+ installed
- [ ] Virtual environment created and activated
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Dataset organized (`python organize_dataset.py`)
- [ ] Model trained (`python train_model.py`)
- [ ] Detection tested (`python detect_video.py`)

## 🔍 Verify Installation

```bash
# Make sure you're in venv (not conda base)
# You should see (venv) in your prompt, NOT (base)

# Check NumPy version (should be 1.x.x, NOT 2.x.x)
python3 -c "import numpy; print('NumPy:', numpy.__version__)"

# Check PyTorch MPS
python3 -c "import torch; print('MPS:', torch.backends.mps.is_available())"

# Check YOLOv8
python3 -c "from ultralytics import YOLO; print('YOLOv8: OK')"

# Check OpenCV
python3 -c "import cv2; print('OpenCV:', cv2.__version__)"
```

## ⚠️ Common Issue: NumPy 2.x Compatibility

If you see `AttributeError: _ARRAY_API not found`:

```bash
# Make sure you're using venv, not conda base
conda deactivate  # If you see (base)
source venv/bin/activate  # Should see (venv)

# Run the fix script
./fix_numpy_issue.sh

# Or manually:
pip uninstall numpy opencv-python opencv-contrib-python -y
pip install -r requirements.txt
```

## 💡 Common Commands

```bash
# Train with custom settings
python train_model.py

# Detect with custom confidence
python detect_video.py --source 0 --conf 0.3

# Track with custom model
python track_video.py --model runs/train/counter_drone/weights/best.pt --source test.mp4
```

## 📖 Full Documentation

See [README.md](README.md) for complete documentation.


