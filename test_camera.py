"""
Camera Test Script
Test camera access and list available cameras.
"""

import cv2
import sys


def test_camera(camera_index=0):
    """
    Test if a camera is accessible.
    
    Args:
        camera_index (int): Camera index to test
    """
    print(f"Testing camera {camera_index}...")
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print(f"❌ Camera {camera_index} is NOT accessible")
        return False
    
    # Try to read a frame
    ret, frame = cap.read()
    
    if not ret or frame is None:
        print(f"⚠ Camera {camera_index} opened but cannot read frames")
        cap.release()
        return False
    
    # Get camera properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"✓ Camera {camera_index} is accessible")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps}")
    
    cap.release()
    return True


def list_cameras(max_cameras=5):
    """
    List all accessible cameras.
    
    Args:
        max_cameras (int): Maximum number of cameras to check
    """
    print("="*60)
    print("Camera Detection Test")
    print("="*60)
    print(f"\nChecking cameras 0 to {max_cameras-1}...\n")
    
    accessible_cameras = []
    
    for i in range(max_cameras):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                accessible_cameras.append(i)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"✓ Camera {i}: {width}x{height}")
            cap.release()
        else:
            print(f"✗ Camera {i}: Not accessible")
    
    print("\n" + "="*60)
    if accessible_cameras:
        print(f"Found {len(accessible_cameras)} accessible camera(s): {accessible_cameras}")
        print(f"\nYou can use: python detect_video.py --source {accessible_cameras[0]}")
    else:
        print("❌ No accessible cameras found!")
        print("\n" + "="*60)
        print("TROUBLESHOOTING (macOS)")
        print("="*60)
        print("1. Go to System Settings > Privacy & Security > Camera")
        print("2. Enable camera access for:")
        print("   - Terminal (if running from terminal)")
        print("   - Python (if available)")
        print("   - VS Code (if running from VS Code)")
        print("3. Restart the application")
        print("4. Make sure no other app is using the camera")
        print("="*60)
        return False
    
    print("="*60)
    return True


def main():
    """
    Main function.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="Test camera access")
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index to test (default: 0)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all accessible cameras",
    )
    
    args = parser.parse_args()
    
    if args.list:
        success = list_cameras()
        sys.exit(0 if success else 1)
    else:
        success = test_camera(args.camera)
        if not success:
            print("\n" + "="*60)
            print("TROUBLESHOOTING (macOS)")
            print("="*60)
            print("1. Go to System Settings > Privacy & Security > Camera")
            print("2. Enable camera access for:")
            print("   - Terminal (if running from terminal)")
            print("   - Python (if available)")
            print("   - VS Code (if running from VS Code)")
            print("3. Restart the application")
            print("4. Try: python test_camera.py --list")
            print("="*60)
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()


