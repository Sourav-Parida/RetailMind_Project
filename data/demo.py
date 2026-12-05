from pathlib import Path 

import zipfile  
# Repository root 

ROOT = Path(__file__).resolve().parent  
DATA_DIR = ROOT / "Fashion_Product_Images_Small"
ZIP_PATH = DATA_DIR / "archive.zip"
DATA_DIR.mkdir(parents=True, exist_ok=True)  

if not ZIP_PATH.exists():     
    raise FileNotFoundError(f"ZIP file not found: {ZIP_PATH}")  
    
print("Extracting dataset...")  

with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:     
    zip_ref.extractall(DATA_DIR)  
    
print("Extraction completed!")
print(f"Dataset extracted to: {DATA_DIR}")