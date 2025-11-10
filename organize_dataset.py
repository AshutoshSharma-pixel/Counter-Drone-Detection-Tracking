"""
Dataset Organization Script
Organizes the drone dataset into train/valid splits with proper folder structure.

This script:
1. Reads images and labels from the source directory
2. Splits them into train/valid sets (80/20 by default)
3. Creates the required folder structure
4. Copies files to appropriate directories
"""

import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm


def organize_dataset(
    source_dir="Drone Dataset/drone_dataset_yolo/dataset_txt",
    target_dir="Drone Dataset/drone_dataset_yolo",
    train_ratio=0.8,
    random_seed=42
):
    """
    Organize dataset into train/valid splits.
    
    Args:
        source_dir (str): Source directory containing images and labels
        target_dir (str): Target directory for organized dataset
        train_ratio (float): Ratio of training data (default: 0.8)
        random_seed (int): Random seed for reproducibility
    """
    # Set random seed for reproducibility
    random.seed(random_seed)
    
    # Paths
    source_path = Path(source_dir)
    target_path = Path(target_dir)
    
    # Check if source directory exists
    if not source_path.exists():
        print(f"❌ Error: Source directory not found: {source_dir}")
        return False
    
    # Create target directory structure
    dirs_to_create = [
        target_path / "images" / "train",
        target_path / "images" / "valid",
        target_path / "labels" / "train",
        target_path / "labels" / "valid",
    ]
    
    for dir_path in dirs_to_create:
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {dir_path}")
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(source_path.glob(f"*{ext}")))
        image_files.extend(list(source_path.glob(f"*{ext.upper()}")))
    
    if not image_files:
        print(f"❌ Error: No image files found in {source_dir}")
        return False
    
    print(f"\nFound {len(image_files)} image files")
    
    # Shuffle and split
    image_files = sorted(image_files)
    random.shuffle(image_files)
    
    split_index = int(len(image_files) * train_ratio)
    train_images = image_files[:split_index]
    valid_images = image_files[split_index:]
    
    print(f"Training images: {len(train_images)}")
    print(f"Validation images: {len(valid_images)}")
    print(f"\nOrganizing dataset...")
    
    # Copy training images and labels
    train_count = 0
    valid_count = 0
    missing_labels = 0
    
    for img_file in tqdm(train_images, desc="Processing training set"):
        # Copy image
        dest_img = target_path / "images" / "train" / img_file.name
        shutil.copy2(img_file, dest_img)
        
        # Copy corresponding label
        label_file = source_path / f"{img_file.stem}.txt"
        if label_file.exists():
            dest_label = target_path / "labels" / "train" / label_file.name
            shutil.copy2(label_file, dest_label)
            train_count += 1
        else:
            missing_labels += 1
            print(f"⚠ Warning: Label not found for {img_file.name}")
    
    # Copy validation images and labels
    for img_file in tqdm(valid_images, desc="Processing validation set"):
        # Copy image
        dest_img = target_path / "images" / "valid" / img_file.name
        shutil.copy2(img_file, dest_img)
        
        # Copy corresponding label
        label_file = source_path / f"{img_file.stem}.txt"
        if label_file.exists():
            dest_label = target_path / "labels" / "valid" / label_file.name
            shutil.copy2(label_file, dest_label)
            valid_count += 1
        else:
            missing_labels += 1
            print(f"⚠ Warning: Label not found for {img_file.name}")
    
    # Summary
    print("\n" + "="*60)
    print("Dataset Organization Complete!")
    print("="*60)
    print(f"Training set: {train_count} images")
    print(f"Validation set: {valid_count} images")
    if missing_labels > 0:
        print(f"⚠ Missing labels: {missing_labels}")
    print(f"\nDataset structure:")
    print(f"  {target_dir}/")
    print(f"    ├── images/")
    print(f"    │   ├── train/ ({train_count} images)")
    print(f"    │   └── valid/ ({valid_count} images)")
    print(f"    └── labels/")
    print(f"        ├── train/ ({train_count} labels)")
    print(f"        └── valid/ ({valid_count} labels)")
    print("="*60)
    
    return True


def main():
    """
    Main function.
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Organize drone dataset into train/valid splits"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="Drone Dataset/drone_dataset_yolo/dataset_txt",
        help="Source directory with images and labels",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="Drone Dataset/drone_dataset_yolo",
        help="Target directory for organized dataset",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Training data ratio (default: 0.8)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("Dataset Organization Script")
    print("="*60)
    print(f"Source: {args.source}")
    print(f"Target: {args.target}")
    print(f"Train ratio: {args.train_ratio}")
    print(f"Random seed: {args.seed}")
    print("="*60 + "\n")
    
    # Organize dataset
    success = organize_dataset(
        source_dir=args.source,
        target_dir=args.target,
        train_ratio=args.train_ratio,
        random_seed=args.seed,
    )
    
    if success:
        print("\n✓ Dataset organized successfully!")
        print("You can now run train_model.py to start training.")
    else:
        print("\n❌ Dataset organization failed!")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())


