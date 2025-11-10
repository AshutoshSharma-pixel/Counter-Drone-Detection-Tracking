"""
Counter-Drone Detection and Tracking System
Video/Webcam Detection Script

This script loads a trained YOLOv8 model and performs real-time detection
on video files or webcam feeds.
"""

import cv2
import torch
from ultralytics import YOLO
import argparse
import os
from pathlib import Path


def get_device():
    """
    Determine the best available device for inference.
    Prioritizes MPS (Apple Silicon) > CUDA > CPU.
    
    Returns:
        str: Device string ('mps', 'cuda', or 'cpu')
    """
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    else:
        return "cpu"


def detect_video(model_path, source, conf_threshold=0.25, device="cpu"):
    """
    Perform detection on video or webcam feed.
    
    Args:
        model_path (str): Path to the trained YOLOv8 model weights
        source (str or int): Video file path or webcam index (0 for default webcam)
        conf_threshold (float): Confidence threshold for detections (0-1)
        device (str): Device to use for inference ('mps', 'cuda', or 'cpu')
    """
    # Load the trained model
    if not os.path.exists(model_path):
        print(f"❌ Error: Model file not found at {model_path}")
        print("Please train the model first using train_model.py")
        return
    
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)
    model.to(device)
    print(f"✓ Model loaded successfully on device: {device}")
    
    # Determine source type
    if isinstance(source, str):
        if not os.path.exists(source):
            print(f"❌ Error: Video file not found at {source}")
            print(f"\nPlease provide a valid video file path.")
            print(f"Example: python detect_video.py --source path/to/video.mp4")
            print(f"\nSupported formats: MP4, AVI, MOV, MKV")
            return
        print(f"Processing video: {source}")
    else:
        print(f"Processing webcam (index {source})")
        print("⚠ Note: On macOS, you may need to grant camera permission to Terminal/Python")
    
    # Open video source
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print(f"\n❌ Error: Could not open video source: {source}")
        
        if isinstance(source, int):
            print("\n" + "="*60)
            print("WEBCAM PERMISSION ISSUE (macOS)")
            print("="*60)
            print("To fix camera access on macOS:")
            print("1. Go to System Settings > Privacy & Security > Camera")
            print("2. Enable camera access for:")
            print("   - Terminal (if running from terminal)")
            print("   - Python (if available)")
            print("   - VS Code (if running from VS Code)")
            print("3. Restart the application and try again")
            print("\nAlternative: Use a video file instead:")
            print("   python detect_video.py --source path/to/video.mp4")
            print("="*60)
        else:
            print(f"\nPossible issues:")
            print(f"- File path is incorrect: {source}")
            print(f"- File format not supported")
            print(f"- File is corrupted")
            print(f"\nTry:")
            print(f"- Verify the file exists: ls -la '{source}'")
            print(f"- Use absolute path instead of relative path")
        return
    
    # Get video properties (for video files)
    if isinstance(source, str):
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Video properties: {width}x{height} @ {fps} FPS ({total_frames} frames)")
    else:
        # For webcam, get resolution
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Webcam resolution: {width}x{height}")
    
    print("\nPress 'q' to quit, 's' to save current frame")
    print("="*60)
    
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("End of video or failed to read frame")
                break
            
            frame_count += 1
            
            # Run inference
            results = model(frame, conf=conf_threshold, device=device, verbose=False)
            
            # Draw bounding boxes and labels
            annotated_frame = results[0].plot()
            
            # Add FPS and frame counter (optional)
            cv2.putText(
                annotated_frame,
                f"Frame: {frame_count} | Conf: {conf_threshold}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            
            # Display the frame
            cv2.imshow("Counter-Drone Detection", annotated_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nQuitting...")
                break
            elif key == ord('s'):
                # Save current frame
                output_path = f"detected_frame_{frame_count}.jpg"
                cv2.imwrite(output_path, annotated_frame)
                print(f"Saved frame to: {output_path}")
            
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print(f"\nProcessed {frame_count} frames")
        print("Detection completed!")


def main():
    """
    Main function with command-line argument parsing.
    """
    parser = argparse.ArgumentParser(
        description="Counter-Drone Detection on Video/Webcam"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="runs/train/counter_drone/weights/best.pt",
        help="Path to trained model weights (default: runs/train/counter_drone/weights/best.pt)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Video file path or webcam index (default: 0 for webcam)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25)",
    )
    
    args = parser.parse_args()
    
    # Get device
    device = get_device()
    print(f"Using device: {device}")
    
    # Convert source to int if it's a webcam index
    try:
        source = int(args.source)
    except ValueError:
        source = args.source
    
    # Run detection
    detect_video(
        model_path=args.model,
        source=source,
        conf_threshold=args.conf,
        device=device,
    )


if __name__ == "__main__":
    main()

