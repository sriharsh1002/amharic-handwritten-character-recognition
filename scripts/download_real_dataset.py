import os
import requests
import zipfile
from pathlib import Path
import shutil

def download_real_amharic_dataset():
    """Download Fetulhak's real handwritten dataset"""
    project_root = Path(__file__).resolve().parent.parent
    dataset_dir = project_root / "real_dataset"
    dataset_dir.mkdir(exist_ok=True)
    
    print("📥 Downloading REAL handwritten Amharic dataset...")
    
    # GitHub raw dataset links (direct ZIP)
    github_zip = "https://github.com/Fetulhak/Handwritten-Amharic-character-Dataset/archive/refs/heads/master.zip"
    
    zip_path = dataset_dir / "amharic_dataset.zip"
    
    # Download
    print("Downloading ~50MB dataset...")
    response = requests.get(github_zip, stream=True)
    with open(zip_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    
    # Extract
    print("Extracting...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(dataset_dir)
    
    # Move to clean structure
    extracted = dataset_dir / "Handwritten-Amharic-character-Dataset-master"
    if extracted.exists():
        shutil.move(extracted / "Amharic Handwritten Character Dataset", dataset_dir / "images")
    
    # Cleanup
    zip_path.unlink()
    
    print(f"✅ REAL dataset ready: {dataset_dir / 'images'}")
    print("📂 Contains 34 folders (ሀ, ሁ, ...) with 1000s of handwritten PNGs")
    print("🚀 Run: python scripts/import_real_dataset.py")

if __name__ == "__main__":
    download_real_amharic_dataset()
