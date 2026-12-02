# 🌿 CropGuard — Crop Disease Detection System
### AI-powered plant disease detection using Deep Learning

---

## 📁 Project Structure
```
crop_disease_detection/
├── train_model.py        ← ML training script (run this first)
├── app.py                ← Flask web application
├── predict.py            ← Command-line quick predictor
├── download_dataset.py   ← Dataset downloader helper
├── requirements.txt      ← Python dependencies
├── templates/
│   └── index.html        ← Web UI (upload photo here)
├── models/               ← Saved model files (created after training)
│   ├── crop_disease_model.h5
│   └── class_names.json
├── dataset/              ← Place PlantVillage dataset here
│   └── plantvillage/
│       ├── Tomato___Early_blight/
│       ├── Potato___Late_blight/
│       └── ... (38 folders)
└── plots/                ← Training charts (created after training)
```

---

## 🚀 STEP-BY-STEP SETUP

### STEP 1 — Install Python & Dependencies
```bash
# Check Python version (need 3.8+)
python --version

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# Install all packages
pip install -r requirements.txt
```

### STEP 2 — Download the Dataset
```bash
python download_dataset.py
```
Choose option 1 (Kaggle) or download manually from:
👉 https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset

Extract to: `dataset/plantvillage/`

Your folder should look like:
```
dataset/plantvillage/
├── Apple___Apple_scab/          (630 images)
├── Apple___Black_rot/           (621 images)
├── Tomato___Early_blight/       (1000 images)
├── Tomato___healthy/            (1591 images)
└── ... 38 total folders
```

### STEP 3 — Train the Model
```bash
python train_model.py
```
⏱ Training time:
- With GPU: ~15-30 minutes
- Without GPU (CPU only): ~2-4 hours

What happens:
1. Loads PlantVillage images
2. Applies data augmentation
3. Trains MobileNetV2 (Transfer Learning)
4. Fine-tunes top layers
5. Saves model to `models/crop_disease_model.h5`

### STEP 4 — Run the Web App
```bash
python app.py
```
Open your browser: **http://localhost:5000**

Upload a leaf photo → Get instant disease detection! 🎉

### STEP 5 — Command Line Prediction (Optional)
```bash
python predict.py path/to/leaf.jpg
```

---

## 🤖 Model Architecture

```
Input Image (224×224×3)
        ↓
MobileNetV2 (pretrained on ImageNet)
  - 154 convolutional layers
  - Learns visual features
        ↓
GlobalAveragePooling2D
        ↓
Dense(512) + ReLU + Dropout(0.4)
        ↓
Dense(256) + ReLU + Dropout(0.3)
        ↓
Dense(38) + Softmax
        ↓
Disease Class + Confidence %
```

**Why MobileNetV2?**
- Lightweight (efficient on CPU)
- High accuracy on plant images
- Pre-trained on 1.2M ImageNet images
- Fast inference (~50ms per image)

---

## 🌾 Supported Crops & Diseases (38 Classes)

| Crop | Diseases Detected |
|------|-------------------|
| 🍎 Apple | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| 🍇 Grape | Black Rot, Esca, Leaf Blight, Healthy |
| 🍅 Tomato | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria, Spider Mites, Target Spot, Yellow Leaf Curl, Mosaic Virus, Healthy |
| 🥔 Potato | Early Blight, Late Blight, Healthy |
| 🌽 Corn | Gray Leaf Spot, Common Rust, Northern Blight, Healthy |
| 🫑 Pepper | Bacterial Spot, Healthy |
| 🍑 Peach | Bacterial Spot, Healthy |
| 🍊 Orange | Citrus Greening |
| 🍒 Cherry | Powdery Mildew, Healthy |
| + more... | Blueberry, Raspberry, Soybean, Squash, Strawberry |

---

## 📊 Expected Model Performance
- **Validation Accuracy**: ~95-97%
- **Dataset**: 87,000+ images
- **Training Time**: 25 epochs with early stopping
- **Model Size**: ~15MB

---

## 💡 Tips for Better Results
1. **Image Quality**: Take close-up, well-lit photos of leaves
2. **Clear background**: Single leaf against plain background works best
3. **Diseased area**: Make sure the diseased part is visible
4. **Avoid blurry images**: Hold camera steady

---

## 🔧 Troubleshooting

**Problem**: `ModuleNotFoundError`
**Fix**: `pip install -r requirements.txt`

**Problem**: Model not found error
**Fix**: Run `python train_model.py` first

**Problem**: Training is too slow
**Fix**: Install CUDA + tensorflow-gpu, or use Google Colab (free GPU)

**Problem**: Low accuracy
**Fix**: Use full PlantVillage dataset (not sample), train for more epochs

---

## ☁ Run on Google Colab (Free GPU!)
1. Upload this project to Google Drive
2. Open Google Colab: colab.research.google.com
3. Connect to T4 GPU runtime
4. Mount Drive and run training — 10x faster!
