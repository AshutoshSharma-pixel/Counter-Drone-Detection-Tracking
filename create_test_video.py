"""
Create Test Video from Dataset Images
Creates a simple test video from dataset images for testing detection.
"""

import cv2
import os
from pathlib import Path
import glob


def create_test_video(
    image_dir="Drone Dataset/drone_dataset_yolo/images/valid",
    output_video="test_video.mp4",
    fps=10,
    duration_seconds=5
):
    """
    Create a test video from dataset images.
    
    Args:
        image_dir (str): Directory containing images
        output_video (str): Output video filename
        fps (int): Frames per second
        duration_seconds (int): Duration of video in seconds
    """
    image_dir = Path(image_dir)
    
    if not image_dir.exists():
        print(f"❌ Error: Image directory not found: {image_dir}")
        return False
    
    # Get all image files
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    images = []
    for ext in image_extensions:
        images.extend(list(image_dir.glob(ext)))
        images.extend(list(image_dir.glob(ext.upper())))
    
    if not images:
        print(f"❌ Error: No images found in {image_dir}")
        return False
    
    images = sorted(images)[:fps * duration_seconds]  # Limit to needed frames
    
    if not images:
        print(f"❌ Error: Not enough images (need at least {fps * duration_seconds})")
        return False
    
    print(f"Found {len(images)} images")
    print(f"Creating video: {output_video} ({duration_seconds}s @ {fps} fps)")
    
    # Read first image to get dimensions
    first_image = cv2.imread(str(images[0]))
    if first_image is None:
        print(f"❌ Error: Could not read first image: {images[0]}")
        return False
    
    height, width, _ = first_image.shape
    print(f"Video dimensions: {width}x{height}")
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"❌ Error: Could not create video writer")
        return False
    
    # Write frames
    frame_count = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is not None:
            # Resize if needed
            if img.shape[:2] != (height, width):
                img = cv2.resize(img, (width, height))
            out.write(img)
            frame_count += 1
        else:
            print(f"⚠ Warning: Could not read {img_path}")
    
    # Release video writer
    out.release()
    
    print(f"✓ Video created: {output_video}")
    print(f"  Frames: {frame_count}")
    print(f"  Duration: {frame_count / fps:.1f}s")
    print(f"\nYou can now use: python detect_video.py --source {output_video}")
    
    return True


def main():
    """
    Main function.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="Create test video from dataset images")
    parser.add_argument(
        "--input",
        type=str,
        default="Drone Dataset/drone_dataset_yolo/images/valid",
        help="Input directory with images",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="test_video.mp4",
        help="Output video filename",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="Frames per second (default: 10)",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=5,
        help="Duration in seconds (default: 5)",
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("Create Test Video from Dataset")
    print("="*60)
    print(f"Input directory: {args.input}")
    print(f"Output video: {args.output}")
    print(f"FPS: {args.fps}")
    print(f"Duration: {args.duration}s")
    print("="*60 + "\n")
    
    success = create_test_video(
        image_dir=args.input,
        output_video=args.output,
        fps=args.fps,
        duration_seconds=args.duration,
    )
    
    return 0 if success else 1


if __name__ == "__main__":
    exit(main())


