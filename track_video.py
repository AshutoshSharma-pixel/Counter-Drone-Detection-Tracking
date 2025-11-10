"""
Counter-Drone Detection and Tracking System
Video/Webcam Tracking Script with Norfair Tracker

This script loads a trained YOLOv8 model and performs real-time detection
and tracking on video files or webcam feeds using Norfair tracker.
"""

import cv2
import torch
from ultralytics import YOLO
import argparse
import os
import numpy as np
from typing import List, Tuple

# Try to import Norfair, fallback to simple tracking if not available
try:
    from norfair import Detection, Tracker, Video, draw_points, draw_boxes
    NORFAIR_AVAILABLE = True
except ImportError:
    NORFAIR_AVAILABLE = False
    print("⚠ Norfair not installed. Using simple tracking fallback.")
    print("Install with: pip install norfair")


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


def yolo_to_norfair_detections(yolo_results, conf_threshold: float = 0.25):
    """
    Convert YOLOv8 results to Norfair Detection objects.
    
    Args:
        yolo_results: YOLOv8 detection results
        conf_threshold: Confidence threshold
        
    Returns:
        List of Norfair Detection objects
    """
    if not NORFAIR_AVAILABLE:
        return []
    
    detections = []
    results = yolo_results[0]
    
    # Extract boxes, scores, and classes
    boxes = results.boxes.xyxy.cpu().numpy()
    scores = results.boxes.conf.cpu().numpy()
    classes = results.boxes.cls.cpu().numpy()
    
    for box, score, cls in zip(boxes, scores, classes):
        if score >= conf_threshold:
            # Convert box coordinates to center point and size
            x1, y1, x2, y2 = box
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            width = x2 - x1
            height = y2 - y1
            
            # Create Norfair detection
            points = np.array([[center_x, center_y]])
            detection = Detection(
                points=points,
                scores=np.array([score]),
                label=int(cls),
            )
            detections.append((detection, (x1, y1, x2, y2), score, int(cls)))
    
    return detections


def draw_tracking_results(frame, tracked_objects, detections_with_boxes, class_names=None):
    """
    Draw tracking results on frame with trails and IDs.
    
    Args:
        frame: Input frame
        tracked_objects: List of tracked objects from Norfair
        detections_with_boxes: List of (detection, box, score, cls) tuples
        class_names: Optional list of class names
    """
    # Color palette for different track IDs
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
        (128, 0, 128), (255, 165, 0), (0, 128, 128),
    ]
    
    # Draw tracked objects
    for tracked_obj in tracked_objects:
        track_id = tracked_obj.id
        color = colors[track_id % len(colors)]
        
        # Get the latest point
        if tracked_obj.estimate is not None and len(tracked_obj.estimate) > 0:
            point = tracked_obj.estimate[0]
            x, y = int(point[0]), int(point[1])
            
            # Draw trail (history of points)
            if len(tracked_obj.points) > 1:
                points = [(int(p[0]), int(p[1])) for p in tracked_obj.points[-10:]]  # Last 10 points
                for i in range(1, len(points)):
                    cv2.line(frame, points[i-1], points[i], color, 2)
            
            # Draw current position
            cv2.circle(frame, (x, y), 5, color, -1)
            
            # Find corresponding box and draw it
            for detection, box, score, cls in detections_with_boxes:
                if detection == tracked_obj.last_detection:
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw label with ID
                    label = f"ID: {track_id}"
                    if class_names and cls < len(class_names):
                        label += f" | {class_names[cls]}"
                    label += f" | {score:.2f}"
                    
                    # Label background
                    (text_width, text_height), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                    )
                    cv2.rectangle(
                        frame,
                        (x1, y1 - text_height - 5),
                        (x1 + text_width, y1),
                        color,
                        -1,
                    )
                    
                    # Label text
                    cv2.putText(
                        frame,
                        label,
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                    )
                    break


def simple_tracking_fallback(frame, boxes, scores, classes, tracked_objects_history):
    """
    Simple tracking fallback when Norfair is not available.
    Uses basic IoU-based tracking.
    """
    # This is a simplified version - for production, use a proper tracker
    # For now, just draw boxes with frame numbers
    for i, (box, score, cls) in enumerate(zip(boxes, scores, classes)):
        x1, y1, x2, y2 = map(int, box)
        color = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        label = f"Drone {i+1} | {score:.2f}"
        cv2.putText(
            frame,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )


def track_video(model_path, source, conf_threshold=0.25, device="cpu"):
    """
    Perform detection and tracking on video or webcam feed.
    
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
    
    # Initialize tracker if Norfair is available
    if NORFAIR_AVAILABLE:
        tracker = Tracker(
            distance_function="euclidean",
            distance_threshold=50,  # Maximum distance for same object
            initialization_delay=1,
            hit_counter_max=30,
        )
        print("✓ Norfair tracker initialized")
    else:
        tracker = None
        print("⚠ Using simple tracking fallback")
    
    # Determine source type
    if isinstance(source, str):
        if not os.path.exists(source):
            print(f"❌ Error: Video file not found at {source}")
            print(f"\nPlease provide a valid video file path.")
            print(f"Example: python track_video.py --source path/to/video.mp4")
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
            print("   python track_video.py --source path/to/video.mp4")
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
    tracked_objects_history = []
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("End of video or failed to read frame")
                break
            
            frame_count += 1
            
            # Run inference
            results = model(frame, conf=conf_threshold, device=device, verbose=False)
            
            if NORFAIR_AVAILABLE and tracker is not None:
                # Convert YOLO results to Norfair detections
                detections_with_boxes = yolo_to_norfair_detections(results, conf_threshold)
                detections = [det for det, _, _, _ in detections_with_boxes]
                
                # Update tracker
                tracked_objects = tracker.update(detections=detections)
                
                # Draw tracking results
                draw_tracking_results(frame, tracked_objects, detections_with_boxes)
            else:
                # Fallback: simple detection display
                boxes = results[0].boxes.xyxy.cpu().numpy()
                scores = results[0].boxes.conf.cpu().numpy()
                classes = results[0].boxes.cls.cpu().numpy()
                simple_tracking_fallback(frame, boxes, scores, classes, tracked_objects_history)
            
            # Add frame counter
            cv2.putText(
                frame,
                f"Frame: {frame_count} | Conf: {conf_threshold}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            
            # Display the frame
            cv2.imshow("Counter-Drone Detection & Tracking", frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nQuitting...")
                break
            elif key == ord('s'):
                # Save current frame
                output_path = f"tracked_frame_{frame_count}.jpg"
                cv2.imwrite(output_path, frame)
                print(f"Saved frame to: {output_path}")
            
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print(f"\nProcessed {frame_count} frames")
        print("Tracking completed!")


def main():
    """
    Main function with command-line argument parsing.
    """
    parser = argparse.ArgumentParser(
        description="Counter-Drone Detection and Tracking on Video/Webcam"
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
    
    # Run tracking
    track_video(
        model_path=args.model,
        source=source,
        conf_threshold=args.conf,
        device=device,
    )


if __name__ == "__main__":
    main()

