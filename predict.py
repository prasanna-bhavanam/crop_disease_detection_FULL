"""
=============================================================
  CROP DISEASE DETECTION — QUICK PREDICT SCRIPT
  Usage: python predict.py path/to/leaf_image.jpg
=============================================================
"""

import sys
import numpy as np
import json
import os
import tensorflow as tf
from PIL import Image

MODEL_PATH = "models/crop_disease_model.h5"
CLASS_NAMES_PATH = "models/class_names.json"
IMG_SIZE = 224

DISEASE_ADVICE = {
    "healthy": ("✅ HEALTHY", "No disease detected. Keep up good farming practices!"),
    "Early_blight": ("⚠ EARLY BLIGHT", "Apply chlorothalonil fungicide. Remove lower infected leaves."),
    "Late_blight": ("🚨 LATE BLIGHT", "URGENT: Apply metalaxyl. Remove infected plants immediately."),
    "Common_rust": ("⚠ COMMON RUST", "Apply triazole fungicide. Consider resistant varieties next season."),
    "Black_rot": ("⚠ BLACK ROT", "Prune dead wood. Apply copper-based fungicide."),
    "Bacterial_spot": ("⚠ BACTERIAL SPOT", "Copper bactericide. Avoid overhead watering."),
    "Leaf_Mold": ("⚠ LEAF MOLD", "Improve ventilation. Apply fungicide."),
    "Powdery_mildew": ("⚠ POWDERY MILDEW", "Apply sulfur-based fungicide. Reduce humidity."),
}


def predict(image_path):
    # Load model
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found: {MODEL_PATH}")
        print("   Run: python train_model.py")
        return
    
    print(f"Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    with open(CLASS_NAMES_PATH) as f:
        class_names = {int(k): v for k, v in json.load(f).items()}
    
    # Preprocess image
    img = Image.open(image_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, 0)
    
    # Predict
    preds = model.predict(arr, verbose=0)[0]
    top3 = np.argsort(preds)[::-1][:3]
    
    print(f"\n{'='*50}")
    print(f"  CROP DISEASE DETECTION RESULTS")
    print(f"  Image: {os.path.basename(image_path)}")
    print(f"{'='*50}\n")
    
    for i, idx in enumerate(top3):
        name = class_names[idx]
        conf = preds[idx] * 100
        
        # Find advice
        advice = "Consult local agricultural extension office."
        icon = "🔍"
        for key, (ico, adv) in DISEASE_ADVICE.items():
            if key.lower() in name.lower():
                icon = ico.split()[0]
                advice = adv
                break
        
        display = name.replace("___", " — ").replace("_", " ")
        bar = "█" * int(conf / 5) + "░" * (20 - int(conf / 5))
        
        print(f"  #{i+1}  {icon} {display}")
        print(f"       [{bar}] {conf:.1f}%")
        if i == 0:
            print(f"       💡 {advice}")
        print()
    
    print(f"{'='*50}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        print("Example: python predict.py leaf.jpg")
        sys.exit(1)
    
    predict(sys.argv[1])
