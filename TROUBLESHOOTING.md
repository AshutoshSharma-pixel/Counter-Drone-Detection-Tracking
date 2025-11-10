# Troubleshooting Guide

## Common Issues and Solutions

### 🔴 Issue 1: Webcam Permission Denied (macOS)

**Error Message:**
```
OpenCV: not authorized to capture video (status 0), requesting...
OpenCV: camera failed to properly initialize!
❌ Error: Could not open video source: 0
```

**Solution:**

1. **Grant Camera Permission:**
   - Open **System Settings** (⚙️ icon)
   - Go to **Privacy & Security**
   - Click on **Camera**
   - Enable camera access for:
     - **Terminal** (if running from terminal)
     - **Python** (if it appears in the list)
     - **VS Code** (if running from VS Code)

2. **Restart Application:**
   - Close and restart Terminal or VS Code
   - Try again: `python detect_video.py --source 0`

3. **Test Camera Access:**
   ```bash
   # List all accessible cameras
   python test_camera.py --list
   
   # Test specific camera
   python test_camera.py --camera 0
   ```

4. **Alternative: Use Video File:**
   If camera still doesn't work, use a video file instead:
   ```bash
   python detect_video.py --source path/to/video.mp4
   ```

---

### 🔴 Issue 2: Video File Not Found

**Error Message:**
```
❌ Error: Video file not found at test.mp4
```

**Solution:**

1. **Check File Path:**
   ```bash
   # Verify file exists
   ls -la test.mp4
   ```

2. **Use Absolute Path:**
   ```bash
   # Instead of relative path
   python detect_video.py --source /absolute/path/to/video.mp4
   ```

3. **Check File Format:**
   - Supported formats: MP4, AVI, MOV, MKV
   - Convert if needed using ffmpeg:
     ```bash
     ffmpeg -i input.mov -c:v libx264 -c:a aac output.mp4
     ```

4. **Download Test Video:**
   If you don't have a video file, you can:
   - Record a video using your phone
   - Download a sample drone video from the internet
   - Use a video from your dataset (if available)

---

### 🔴 Issue 3: Model File Not Found

**Error Message:**
```
❌ Error: Model file not found at runs/train/counter_drone/weights/best.pt
```

**Solution:**

1. **Train the Model First:**
   ```bash
   python train_model.py
   ```

2. **Check if Training Completed:**
   ```bash
   ls -la runs/train/counter_drone/weights/
   ```

3. **Use Pre-trained Model (Alternative):**
   ```bash
   # Use YOLOv8 Nano pre-trained model for testing
   python detect_video.py --model yolov8n.pt --source 0
   ```

---

### 🔴 Issue 4: MPS Not Available

**Error Message:**
```
⚠ Using CPU (MPS/CUDA not available)
```

**Solution:**

1. **Check PyTorch Version:**
   ```bash
   python3 -c "import torch; print(torch.__version__)"
   # Should be 2.0.0 or higher
   ```

2. **Reinstall PyTorch:**
   ```bash
   pip install --upgrade torch torchvision
   ```

3. **Verify MPS Support:**
   ```bash
   python3 -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
   # Should print: MPS available: True
   ```

4. **Check macOS Version:**
   - MPS requires macOS 12.3+ (Monterey or later)
   - Check version: `sw_vers`

---

### 🔴 Issue 5: Out of Memory During Training

**Error Message:**
```
RuntimeError: [enforce fail at ...] DefaultCPUAllocator: can't allocate memory
```

**Solution:**

1. **Reduce Batch Size:**
   Edit `train_model.py`:
   ```python
   BATCH_SIZE = 8  # Reduce from 16 to 8 or lower
   ```

2. **Reduce Image Size:**
   Edit `train_model.py`:
   ```python
   IMGSZ = 416  # Reduce from 640 to 416 or 320
   ```

3. **Close Other Applications:**
   - Close unnecessary applications to free up RAM
   - Restart your Mac if needed

---

### 🔴 Issue 6: Dataset Not Found

**Error Message:**
```
❌ Error: Dataset not found
```

**Solution:**

1. **Organize Dataset:**
   ```bash
   python organize_dataset.py
   ```

2. **Check Dataset Structure:**
   ```bash
   ls -la "Drone Dataset/drone_dataset_yolo/"
   # Should have: images/ and labels/ folders
   ```

3. **Verify data.yaml:**
   - Check that `data.yaml` points to correct path
   - Path should be relative to project root

---

### 🔴 Issue 7: NumPy 2.x Compatibility Error

**Error Message:**
```
A module that was compiled using NumPy 1.x cannot be run in NumPy 2.3.3
AttributeError: _ARRAY_API not found
ImportError: numpy.core.multiarray failed to import
```

**Cause:**
- You're using conda base environment with NumPy 2.x
- OpenCV was compiled with NumPy 1.x and is incompatible with NumPy 2.x

**Solution:**

1. **Deactivate Conda and Use Virtual Environment:**
   ```bash
   # Deactivate conda base environment
   conda deactivate
   
   # Activate project virtual environment
   source venv/bin/activate
   # You should see (venv) in prompt, NOT (base)
   ```

2. **Fix NumPy Version:**
   ```bash
   # Uninstall incompatible packages
   pip uninstall numpy opencv-python opencv-contrib-python -y
   
   # Reinstall with correct versions (NumPy < 2.0)
   pip install -r requirements.txt
   ```

3. **Verify Installation:**
   ```bash
   # Check NumPy version (should be 1.x.x)
   python -c "import numpy; print('NumPy:', numpy.__version__)"
   
   # Check OpenCV (should work)
   python -c "import cv2; print('OpenCV:', cv2.__version__)"
   ```

4. **If Still Issues:**
   ```bash
   # Force reinstall all dependencies
   pip install --force-reinstall -r requirements.txt
   ```

### 🔴 Issue 8: Import Errors

**Error Message:**
```
ModuleNotFoundError: No module named 'ultralytics'
```

**Solution:**

1. **Activate Virtual Environment:**
   ```bash
   source venv/bin/activate
   # Make sure you see (venv) in your prompt, not (base)
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify Installation:**
   ```bash
   python3 -c "from ultralytics import YOLO; print('OK')"
   ```

---

## Quick Diagnostics

Run these commands to diagnose issues:

```bash
# Check Python version
python3 --version  # Should be 3.10+

# Check PyTorch and MPS
python3 -c "import torch; print('PyTorch:', torch.__version__); print('MPS:', torch.backends.mps.is_available())"

# Check YOLOv8
python3 -c "from ultralytics import YOLO; print('YOLOv8: OK')"

# Check OpenCV
python3 -c "import cv2; print('OpenCV:', cv2.__version__)"

# Test camera access
python test_camera.py --list

# Check dataset structure
ls -la "Drone Dataset/drone_dataset_yolo/"

# Check model exists
ls -la runs/train/counter_drone/weights/best.pt
```

---

## Getting Help

If you're still experiencing issues:

1. **Check Error Messages:**
   - Read the full error message
   - Look for specific file paths or module names

2. **Verify Installation:**
   - Run all diagnostic commands above
   - Check that all dependencies are installed

3. **Check Logs:**
   - Training logs: `runs/train/counter_drone/`
   - Python error traceback

4. **Common Solutions:**
   - Restart Terminal/VS Code
   - Reinstall dependencies
   - Check file paths (use absolute paths if needed)
   - Verify permissions (camera, file access)

---

## Still Stuck?

1. Check the [README.md](README.md) for detailed documentation
2. Verify your system meets all requirements
3. Try running the test scripts to isolate the issue
4. Check that all file paths are correct

---

**Last Updated:** 2024


