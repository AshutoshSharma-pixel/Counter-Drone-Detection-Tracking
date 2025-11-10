#!/bin/bash
# Fix NumPy 2.x Compatibility Issue
# This script fixes the NumPy/OpenCV compatibility issue

echo "=========================================="
echo "Fixing NumPy 2.x Compatibility Issue"
echo "=========================================="
echo ""

# Check if venv exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found!"
    echo "Please create it first: python3 -m venv venv"
    exit 1
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Check if we're in the right environment
if [[ "$VIRTUAL_ENV" == "" ]]; then
    echo "❌ Failed to activate virtual environment!"
    exit 1
fi

echo "✓ Virtual environment activated: $VIRTUAL_ENV"
echo ""

# Check current NumPy version
echo "Checking current NumPy version..."
python -c "import numpy; print('Current NumPy version:', numpy.__version__)" 2>/dev/null || echo "NumPy not installed"

echo ""
echo "Fixing NumPy and OpenCV compatibility..."

# Uninstall incompatible packages
echo "1. Uninstalling incompatible packages..."
pip uninstall -y numpy opencv-python opencv-contrib-python 2>/dev/null

# Install correct versions
echo "2. Installing compatible versions..."
pip install --upgrade pip
pip install "numpy>=1.24.0,<2.0.0"
pip install opencv-python>=4.8.0
pip install opencv-contrib-python>=4.8.0

# Verify installation
echo ""
echo "3. Verifying installation..."
python -c "import numpy; print('✓ NumPy version:', numpy.__version__)" || {
    echo "❌ NumPy installation failed!"
    exit 1
}

python -c "import cv2; print('✓ OpenCV version:', cv2.__version__)" || {
    echo "❌ OpenCV installation failed!"
    exit 1
}

echo ""
echo "=========================================="
echo "✓ Fix completed successfully!"
echo "=========================================="
echo ""
echo "You can now run:"
echo "  python test_camera.py --list"
echo "  python detect_video.py --source 0"
echo ""

