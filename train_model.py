"""
Counter-Drone Detection and Tracking System
Training Script for YOLOv8 Nano Model

This script trains a YOLOv8 Nano model on the drone dataset.
Automatically detects and uses MPS (Metal Performance Shaders) on Apple Silicon.
"""

import torch
from ultralytics import YOLO
import os
from pathlib import Path


def get_device():
    """
    Determine the best available device for training.
    Prioritizes MPS (Apple Silicon) > CUDA > CPU.
    
    Returns:
        str: Device string ('mps', 'cuda', or 'cpu')
    """
    if torch.backends.mps.is_available():
        print("✓ MPS (Apple Silicon) backend is available")
        return "mps"
    elif torch.cuda.is_available():
        print("✓ CUDA backend is available")
        return "cuda"
    else:
        print("⚠ Using CPU (MPS/CUDA not available)")
        return "cpu"


def main():
    """
    Main training function.
    """
    # Configuration
    MODEL_NAME = "yolov8n.pt"  # YOLOv8 Nano model
    DATA_YAML = "data.yaml"    # Dataset configuration file
    EPOCHS = 40                # Number of training epochs
    IMGSZ = 640                # Image size for training
    BATCH_SIZE = 16            # Batch size (adjust based on available memory)
    PROJECT_NAME = "counter_drone"  # Project name for saving results
    
    # Get the best available device
    device = get_device()
    
    # Verify data.yaml exists
    if not os.path.exists(DATA_YAML):
        print(f"❌ Error: {DATA_YAML} not found!")
        print("Please create a data.yaml file with your dataset configuration.")
        return
    
    print(f"\n{'='*60}")
    print("Counter-Drone Detection Training")
    print(f"{'='*60}")
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {device}")
    print(f"Epochs: {EPOCHS}")
    print(f"Image Size: {IMGSZ}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"{'='*60}\n")
    
    # Load YOLOv8 Nano model
    print(f"Loading {MODEL_NAME}...")
    model = YOLO(MODEL_NAME)
    
    # Train the model
    print("\nStarting training...")
    try:
        results = model.train(
            data=DATA_YAML,
            epochs=EPOCHS,
            imgsz=IMGSZ,
            batch=BATCH_SIZE,
            device=device,
            project="runs/train",
            name=PROJECT_NAME,
            save=True,
            save_period=10,  # Save checkpoint every 10 epochs
            val=True,        # Run validation during training
            plots=True,      # Generate training plots
            verbose=True,    # Verbose output
        )
        
        print("\n" + "="*60)
        print("Training completed successfully!")
        print("="*60)
        print(f"\nBest model saved at: runs/train/{PROJECT_NAME}/weights/best.pt")
        print(f"Last model saved at: runs/train/{PROJECT_NAME}/weights/last.pt")
        print(f"\nTraining results available at: runs/train/{PROJECT_NAME}/")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        print("\nPlease check:")
        print("1. Dataset paths in data.yaml are correct")
        print("2. Dataset structure matches YOLOv8 format")
        print("3. Sufficient disk space and memory available")
        raise


if __name__ == "__main__":
    main()


