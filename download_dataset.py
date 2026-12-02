"""
=============================================================
  DATASET DOWNLOADER — PlantVillage Dataset
  This script downloads the dataset from Kaggle
=============================================================

OPTION 1: Kaggle (Recommended - 87,000 images, 38 classes)
  1. Create a free account at kaggle.com
  2. Go to Account > API > Create New Token → downloads kaggle.json
  3. Place kaggle.json in ~/.kaggle/kaggle.json
  4. Run: python download_dataset.py

OPTION 2: Manual Download
  Visit: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
  Download and extract to: dataset/plantvillage/

OPTION 3: Google Drive (preprocessed version)
  Visit: https://data.mendeley.com/datasets/tywbtsjrjv/1
"""

import os
import sys
import zipfile

DATASET_PATH = "dataset/plantvillage"

def download_via_kaggle():
    """Download PlantVillage dataset using Kaggle API."""
    try:
        import kaggle
    except ImportError:
        print("Installing kaggle package...")
        os.system("pip install kaggle")
        import kaggle
    
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.exists(kaggle_json):
        print("\n❌ kaggle.json not found!")
        print("Steps:")
        print("  1. Go to https://www.kaggle.com/account")
        print("  2. Click 'Create New API Token'")
        print("  3. Move kaggle.json to ~/.kaggle/kaggle.json")
        print("  4. Run this script again")
        return False
    
    os.chmod(kaggle_json, 0o600)
    os.makedirs("dataset", exist_ok=True)
    
    print("Downloading PlantVillage dataset (~2GB)...")
    os.system("kaggle datasets download -d abdallahalidev/plantvillage-dataset -p dataset/")
    
    zip_path = "dataset/plantvillage-dataset.zip"
    if os.path.exists(zip_path):
        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall("dataset/")
        os.remove(zip_path)
        print(f"✓ Dataset extracted to: dataset/")
        return True
    
    return False


def verify_dataset():
    """Check if dataset is properly structured."""
    if not os.path.exists(DATASET_PATH):
        print(f"❌ Dataset not found at: {DATASET_PATH}")
        return False
    
    classes = [d for d in os.listdir(DATASET_PATH) 
               if os.path.isdir(os.path.join(DATASET_PATH, d))]
    
    if len(classes) == 0:
        print("❌ No class folders found in dataset directory!")
        return False
    
    total_images = 0
    for cls in classes:
        cls_path = os.path.join(DATASET_PATH, cls)
        imgs = [f for f in os.listdir(cls_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        total_images += len(imgs)
    
    print(f"✓ Dataset found!")
    print(f"  Classes: {len(classes)}")
    print(f"  Total images: {total_images:,}")
    print(f"  Path: {DATASET_PATH}")
    return True


def create_sample_dataset():
    """Create a tiny sample dataset for testing (no internet needed)."""
    from PIL import Image
    import random
    
    print("Creating sample dataset for testing...")
    sample_classes = [
        "Tomato___Early_blight",
        "Tomato___healthy",
        "Potato___Late_blight",
        "Corn___Common_rust",
    ]
    
    os.makedirs(DATASET_PATH, exist_ok=True)
    
    for cls in sample_classes:
        cls_dir = os.path.join(DATASET_PATH, cls)
        os.makedirs(cls_dir, exist_ok=True)
        
        for i in range(20):
            img = Image.new('RGB', (224, 224), color=(
                random.randint(50, 150),
                random.randint(100, 200),
                random.randint(30, 100)
            ))
            img.save(os.path.join(cls_dir, f"sample_{i:03d}.jpg"))
    
    print(f"✓ Sample dataset created with {len(sample_classes)} classes (20 images each)")
    print("⚠ This is just for testing. Use real PlantVillage data for accurate predictions.")


if __name__ == "__main__":
    print("\n" + "="*55)
    print("  PlantVillage Dataset Setup")
    print("="*55)
    
    if verify_dataset():
        print("\n✅ Dataset already ready. Run: python train_model.py")
        sys.exit(0)
    
    print("\nChoose an option:")
    print("  1 - Download via Kaggle API (full dataset, ~2GB)")
    print("  2 - Create tiny sample dataset (for testing only)")
    print("  3 - Exit (I'll download manually)")
    
    choice = input("\nEnter choice (1/2/3): ").strip()
    
    if choice == "1":
        success = download_via_kaggle()
        if success:
            verify_dataset()
    elif choice == "2":
        create_sample_dataset()
    else:
        print("\nManual download:")
        print("  https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset")
        print(f"  Extract to: {DATASET_PATH}/")
