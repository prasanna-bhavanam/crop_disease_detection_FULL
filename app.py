"""
=============================================================
  CROP DISEASE DETECTION SYSTEM - WEB APPLICATION
  Flask app: Upload leaf image → Get disease prediction
  Covers all 38 PlantVillage disease classes
=============================================================
"""

from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io, base64, json, os

app = Flask(__name__)

MODEL_PATH      = "models/crop_disease_model.h5"
CLASS_PATH      = "models/class_names.json"
IMG_SIZE        = 224

model       = None
class_names = {}

# ─────────────────────────────────────────────
#  ALL 38 DISEASE INFO
# ─────────────────────────────────────────────
DISEASE_DB = {
    "Apple___Apple_scab": {
        "common": "Apple Scab", "pathogen": "Venturia inaequalis (Fungus)",
        "severity": "Medium", "color": "#E67E22",
        "symptoms": "Dark olive-green to brown scabby lesions on leaves and fruit.",
        "treatment": "Apply captan or myclobutanil at bud-break. Remove fallen leaves.",
        "prevention": "Plant resistant varieties; rake and destroy fallen leaves in autumn."
    },
    "Apple___Black_rot": {
        "common": "Black Rot", "pathogen": "Botryosphaeria obtusa (Fungus)",
        "severity": "High", "color": "#C0392B",
        "symptoms": "Frog-eye leaf spots (dark with tan center); black rotting of fruit.",
        "treatment": "Apply captan or thiophanate-methyl. Prune and remove infected wood.",
        "prevention": "Remove mummified fruit; prune dead branches; avoid bark wounds."
    },
    "Apple___Cedar_apple_rust": {
        "common": "Cedar Apple Rust", "pathogen": "Gymnosporangium juniperi-virginianae (Fungus)",
        "severity": "Medium", "color": "#E67E22",
        "symptoms": "Bright orange-yellow spots on upper leaf surface; tube-like structures underneath.",
        "treatment": "Apply myclobutanil or propiconazole at pink bud stage.",
        "prevention": "Remove nearby juniper/cedar hosts; use resistant apple varieties."
    },
    "Apple___healthy": {
        "common": "Healthy", "pathogen": "None",
        "severity": "None", "color": "#27AE60",
        "symptoms": "No symptoms. Vibrant green leaves with normal texture.",
        "treatment": "No treatment needed.",
        "prevention": "Continue regular monitoring and balanced fertilization."
    },
    "Blueberry___healthy": {
        "common": "Healthy", "pathogen": "None",
        "severity": "None", "color": "#27AE60",
        "symptoms": "Healthy dark green leaves; no lesions or abnormalities.",
        "treatment": "No treatment needed.",
        "prevention": "Maintain soil pH 4.5–5.5; monitor for mummy berry and anthracnose."
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "common": "Powdery Mildew", "pathogen": "Podosphaera clandestina (Fungus)",
        "severity": "Medium", "color": "#E67E22",
        "symptoms": "White powdery coating on leaves; leaf curling and distortion.",
        "treatment": "Apply sulfur, potassium bicarbonate, or trifloxystrobin.",
        "prevention": "Improve air circulation; avoid excessive nitrogen fertilizer."
    },
    "Cherry_(including_sour)___healthy": {
        "common": "Healthy", "pathogen": "None",
        "severity": "None", "color": "#27AE60",
        "symptoms": "Healthy glossy green leaves; no lesions or deformations.",
        "treatment": "No treatment needed.",
        "prevention": "Prune for airflow; avoid overhead irrigation."
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "common": "Gray Leaf Spot", "pathogen": "Cercospora zeae-maydis (Fungus)",
        "severity": "High", "color": "#C0392B",
        "symptoms": "Rectangular gray-tan lesions parallel to leaf veins; severe blighting.",
        "treatment": "Apply strobilurin + triazole fungicides at VT/R1 growth stage.",
        "prevention": "Rotate crops; use resistant hybrids; manage crop residue."
    },
    "Corn_(maize)___Common_rust_": {
        "common": "Common Rust", "pathogen": "Puccinia sorghi (Fungus)",
        "severity": "Medium", "color": "#E67E22",
        "symptoms": "Cinnamon-brown oval pustules on both leaf surfaces.",
        "treatment": "Apply triazole fungicides (propiconazole) early if severe.",
        "prevention": "Plant resistant hybrids; early planting avoids peak spore periods."
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "common": "Northern Leaf Blight", "pathogen": "Exserohilum turcicum (Fungus)",
        "severity": "High", "color": "#C0392B",
        "symptoms": "Large (2.5–15 cm) cigar-shaped tan-gray lesions on leaves.",
        "treatment": "Apply propiconazole or pyraclostrobin at VT stage.",
        "prevention": "Use resistant hybrids; crop rotation; manage corn residue."
    },
    "Corn_(maize)___healthy": {
        "common": "Healthy", "pathogen": "None",
        "severity": "None", "color": "#27AE60",
        "symptoms": "Uniform green color; no lesions; healthy tassel development.",
        "treatment": "No treatment needed.",
        "prevention": "Balanced NPK fertilization; proper plant spacing."
    },
    "Grape___Black_rot": {
        "common": "Black Rot", "pathogen": "Guignardia bidwellii (Fungus)",
        "severity": "High", "color": "#C0392B",
        "symptoms": "Tan circular lesions with dark border on leaves; black mummified berries.",
        "treatment": "Apply mancozeb or myclobutanil; critical timing at bloom.",
        "prevention": "Remove mummified berries; prune for air circulation."
    },
    "Grape___Esca_(Black_Measles)": {
        "common": "Esca / Black Measles", "pathogen": "Phaeomoniella chlamydospora (Fungus complex)",
        "severity": "High", "color": "#C0392B",
        "symptoms": "Tiger-stripe yellowing/reddening between veins; dark spots on berries; sudden vine collapse.",
        "treatment": "No effective chemical cure. Remove and destroy infected wood immediately.",
        "prevention": "Pruning hygiene; wound protectants (Trichoderma); avoid large pruning wounds."
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "common": "Leaf Blight", "pathogen": "Pseudocercospora vitis (Fungus)",
        "severity": "Medium", "color": "#E67E22",
        "symptoms": "Dark brown angular lesions with yellow halo; premature defoliation.",
        "treatment": "Apply mancozeb or copper fungicides preventively.",
        "prevention": "Improve canopy management; avoid excessive overhead irrigation."
    },
    "Grape___healthy": {
        "common": "Healthy", "pathogen": "None",
        "severity": "None", "color": "#27AE60",
        "symptoms": "Lush green leaves; no spots; healthy cluster development.",
        "treatment": "No treatment needed.",
        "prevention": "Regular canopy management; monitor for downy and powdery mildew."
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "common": "Citrus Greening (HLB)", "pathogen": "Candidatus Liberibacter asiaticus (Bacteria)",
        "severity": "Critical", "color": "#922B21",
        "symptoms": "Asymmetric blotchy mottled yellowing; small lopsided bitter fruit; tree decline.",
        "treatment": "NO CURE EXISTS. Remove and destroy infected trees. Control psyllid vector.",
        "prevention": "Strict quarantine; control Asian citrus psyllid with insecticides; use certified budwood."
    },
    "Peach___Bacterial_spot": {
        "common": "Bacterial Spot", "pathogen": "Xanthomonas arboricola pv. pruni (Bacteria)",
        "severity": "Medium", "color": "#E67E22",
        "symptoms": "Water-soaked spots turning dark purple-brown; shot-hole appearance on leaves; fruit cracking.",
        "treatment": "Apply copper bactericides or oxytetracycline preventively.",
        "prevention": "Windbreaks; resistant varieties; avoid overhead irrigation."
    },
    "Peach___healthy": {
        "common": "Healthy", "pathogen": "None",
        "severity": "None", "color": "#27AE60",
        "symptoms": "Bright green leaves; no spots; healthy fruit development.",
        "treatment": "No treatment needed.",
        "prevention": "Fruit thinning; proper pruning; balanced fertilization."
    },
    "Pepper,_bell___Bacterial_spot": {
        "common": "Bacterial Spot", "pathogen": "Xanthomonas euvesicatoria (Bacteria)",
        "severity": "Medium", "color": "#E67E22",
        "symptoms": "Small water-soaked spots turning dark brown with yellow halo; defoliation; fruit lesions.",
        "treatment": "Apply copper hydroxide + mancozeb tank mix; fixed copper sprays.",
        "prevention": "Use disease-free certified seed; drip irrigation; 2-year crop rotation."
    },
    "Pepper,_bell___healthy": {
        "common": "Healthy", "pathogen": "None",
        "severity": "None", "color": "#27AE60",
        "symptoms": "Dark green glossy leaves; healthy fruit without blemishes.",
        "treatment": "No treatment needed.",
        "prevention": "Consistent irrigation; stake plants; monitor for Phytophthora."
    },
    "Potato___Early_blight": {
        "common": "Early Blight", "pathogen": "Alternaria solani (Fungus)",
        "severity": "Medium", "color": "#E67E22",
        "symptoms": "Dark brown concentric ring (target-board) lesions on older lower leaves; yellow halo.",
        "treatment": "Apply chlorothalonil, mancozeb, or azoxystrobin at first sign.",
        "prevention": "Avoid plant stress; adequate potassium; remove infected crop debris."
    },
    "Potato___Late_blight": {
        "common": "Late Blight", "pathogen": "Phytophthora infestans (Oomycete)",
        "severity": "Critical", "color": "#922B21",
        "symptoms": "Water-soaked gray-green lesions rapidly turning brown-black; white sporulation; putrid smell.",
        "treatment": "Apply metalaxyl + mancozeb IMMEDIATELY. Remove infected plants. Apply on 7-day schedule.",
        "prevention": "Use certified seed potatoes; resistant varieties; destroy cull piles; monitor weather forecasts."
    },
    "Potato___healthy": {
        "common": "Healthy", "pathogen": "None",
        "severity": "None", "color": "#27AE60",
        "symptoms": "Uniform green leaflets; healthy stem; no lesions or wilting.",
        "treatment": "No treatment needed.",
        "prevention": "Use certified seed potato; proper hilling; consistent watering."
    },
    "Raspberry___healthy": {
        "common": "Healthy", "pathogen": "None",
        "severity": "None", "color": "#27AE60",
        "symptoms": "Healthy green canes and leaves; no discoloration or wilting.",
        "treatment": "No treatment needed.",
        "prevention": "Trellis support; good air circulation; remove old canes after fruiting."
    },
    "Soybean___healthy": {
        "common": "Healthy", "pathogen": "None",
        "severity": "None", "color": "#27AE60",
        "symptoms": "Trifoliate leaves with uniform green color; vigorous growth.",
        "treatment": "No treatment needed.",
        "prevention": "Inoculate with Bradyrhizobium; avoid soil compaction; monitor for soybean rust."
    },
    "Squash___Powdery_mildew": {
        "common": "Powdery Mildew", "pathogen": "Podosphaera xanthii (Fungus)",
        "severity": "Medium", "color": "#E67E22",
        "symptoms": "White powdery patches on upper leaf surface; yellowing and death of affected leaves.",
        "treatment": "Apply potassium bicarbonate, sulfur, or trifloxystrobin.",
        "prevention": "Plant resistant varieties; proper spacing; avoid shady locations."
    },
    "Strawberry___Leaf_scorch": {
        "common": "Leaf Scorch", "pathogen": "Diplocarpon earlianum (Fungus)",
        "severity": "Medium", "color": "#E67E22",
        "symptoms": "Small dark purple spots enlarging to irregular brown blotches; scorched appearance; defoliation.",
        "treatment": "Apply captan or myclobutanil in early spring and fall.",
        "prevention": "Renovate beds annually; use disease-free runners; improve drainage."
    },
    "Strawberry___healthy": {
        "common": "Healthy", "pathogen": "None",
        "severity": "None", "color": "#27AE60",
        "symptoms": "Bright green leaves; no spots; healthy runners and fruit development.",
        "treatment": "No treatment needed.",
        "prevention": "Renovate annual beds; remove old leaves after harvest; plant in raised beds."
    },
    "Tomato___Bacterial_spot": {
        "common": "Bacterial Spot", "pathogen": "Xanthomonas vesicatoria (Bacteria)",
        "severity": "Medium", "color": "#E67E22",
        "symptoms": "Small water-soaked spots turning dark brown with yellow halo; raised scabby fruit lesions.",
        "treatment": "Apply copper hydroxide + mancozeb tank mix every 5–7 days.",
        "prevention": "Use disease-free transplants; drip irrigation; avoid working plants when wet."
    },
    "Tomato___Early_blight": {
        "common": "Early Blight", "pathogen": "Alternaria solani (Fungus)",
        "severity": "Medium", "color": "#E67E22",
        "symptoms": "Dark brown concentric ring target spots on older lower leaves; stem collar rot.",
        "treatment": "Apply chlorothalonil or mancozeb every 7–10 days from first symptoms.",
        "prevention": "Remove lower leaves; balanced fertilization; mulch around plants."
    },
    "Tomato___Late_blight": {
        "common": "Late Blight", "pathogen": "Phytophthora infestans (Oomycete)",
        "severity": "Critical", "color": "#922B21",
        "symptoms": "Pale green water-soaked lesions turning brown-black rapidly; white mold on leaf undersides.",
        "treatment": "Apply mancozeb or chlorothalonil PREVENTIVELY on 5–7 day schedule. Remove infected plants.",
        "prevention": "Monitor disease forecasts; use certified transplants; destroy infected material immediately."
    },
    "Tomato___Leaf_Mold": {
        "common": "Leaf Mold", "pathogen": "Passalora fulva (Fungus)",
        "severity": "Medium", "color": "#E67E22",
        "symptoms": "Pale green-yellow spots on upper leaf; olive-green velvety mold on lower surface.",
        "treatment": "Apply chlorothalonil or azoxystrobin; improve greenhouse ventilation.",
        "prevention": "Prune for airflow; reduce humidity below 85%; avoid wet foliage."
    },
    "Tomato___Septoria_leaf_spot": {
        "common": "Septoria Leaf Spot", "pathogen": "Septoria lycopersici (Fungus)",
        "severity": "Medium", "color": "#E67E22",
        "symptoms": "Circular spots with gray center, dark border, and tiny black pycnidia; severe defoliation.",
        "treatment": "Apply chlorothalonil or mancozeb every 7–10 days at first signs.",
        "prevention": "Mulch soil; stake plants; crop rotation; remove infected lower leaves."
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "common": "Spider Mite Damage", "pathogen": "Tetranychus urticae (Mite — NOT a fungus!)",
        "severity": "Medium", "color": "#E67E22",
        "symptoms": "Stippling and bronzing of leaves; fine webbing on undersides; bronze to yellow discoloration.",
        "treatment": "Apply miticides: abamectin, bifenazate, or spiromesifen. Do NOT use regular insecticides.",
        "prevention": "Maintain irrigation; avoid dusty conditions; encourage predatory mites (Phytoseiulus)."
    },
    "Tomato___Target_Spot": {
        "common": "Target Spot", "pathogen": "Corynespora cassiicola (Fungus)",
        "severity": "Medium", "color": "#E67E22",
        "symptoms": "Dark brown concentric ring bull's-eye lesions on leaves, fruit, and stems.",
        "treatment": "Apply azoxystrobin, chlorothalonil, or tebuconazole.",
        "prevention": "Improve canopy airflow; avoid overhead irrigation; crop rotation."
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "common": "Yellow Leaf Curl Virus (TYLCV)", "pathogen": "Begomovirus — spread by Whitefly",
        "severity": "High", "color": "#C0392B",
        "symptoms": "Upward leaf curling; yellowing margins; stunted growth; flower drop; severe yield loss.",
        "treatment": "NO CURE. Control whitefly (Bemisia tabaci) with imidacloprid. Remove infected plants.",
        "prevention": "Reflective mulches; yellow sticky traps; insect-proof screens; resistant varieties."
    },
    "Tomato___Tomato_mosaic_virus": {
        "common": "Tomato Mosaic Virus (ToMV)", "pathogen": "Tobamovirus — highly contagious",
        "severity": "High", "color": "#C0392B",
        "symptoms": "Mosaic light/dark green mottling on leaves; distortion; fern-leaf appearance; stunting.",
        "treatment": "NO CURE. Remove and destroy ALL infected plants immediately. Disinfect tools.",
        "prevention": "Use virus-free seed; wash hands before handling plants; disinfect tools with 10% bleach."
    },
    "Tomato___healthy": {
        "common": "Healthy", "pathogen": "None",
        "severity": "None", "color": "#27AE60",
        "symptoms": "Uniform deep green leaves; no spots or mottling; vigorous upright growth.",
        "treatment": "No treatment needed.",
        "prevention": "Balanced NPK; consistent irrigation; inspect undersides of leaves regularly."
    },
}


def load_model_and_classes():
    global model, class_names
    if os.path.exists(MODEL_PATH):
        print("Loading trained model...")
        model = tf.keras.models.load_model(MODEL_PATH)
        print("✓ Model loaded successfully!")
    else:
        print(f"⚠ Model not found at {MODEL_PATH}. Run train_model.py first.")

    if os.path.exists(CLASS_PATH):
        with open(CLASS_PATH) as f:
            data = json.load(f)
        class_names = {int(k): v for k, v in data.items()}


def predict(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    arr = np.expand_dims(np.array(img) / 255.0, 0)
    probs = model.predict(arr, verbose=0)[0]

    top3 = np.argsort(probs)[::-1][:3]
    results = []
    for idx in top3:
        name = class_names.get(idx, f"Class_{idx}")
        info = DISEASE_DB.get(name, {
            "common": name.replace("___", " — ").replace("_", " "),
            "pathogen": "Unknown", "severity": "Unknown", "color": "#7F8C8D",
            "symptoms": "Consult a local agricultural expert.",
            "treatment": "Consult local agricultural extension service.",
            "prevention": "Regular monitoring and good agricultural practices."
        })
        results.append({
            "class_name": name,
            "display_name": info["common"],
            "crop": name.split("___")[0].replace("_", " ") if "___" in name else name,
            "confidence": round(float(probs[idx]) * 100, 2),
            **info
        })
    return results


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict_route():
    if model is None:
        return jsonify({"error": "Model not loaded. Run: python train_model.py", "status": "error"}), 503
    if 'image' not in request.files or request.files['image'].filename == '':
        return jsonify({"error": "No image uploaded", "status": "error"}), 400
    try:
        image_bytes = request.files['image'].read()
        results     = predict(image_bytes)
        img_b64     = base64.b64encode(image_bytes).decode()
        return jsonify({"status": "success", "predictions": results, "image": img_b64})
    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 500


@app.route('/health')
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None, "num_classes": len(class_names)})


@app.route('/diseases')
def diseases():
    return jsonify({"total": len(DISEASE_DB), "diseases": list(DISEASE_DB.keys())})


if __name__ == '__main__':
    load_model_and_classes()
    print("\n🌿 CropGuard running → http://localhost:5000\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
