from flask import Flask, request, jsonify, render_template
import os, pickle
import numpy as np
from backend.ml.feature_extractor import extract_audio_features

app = Flask(__name__, template_folder="../templates")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "ml", "model.pkl")

def load_model():
    if not os.path.exists(MODEL_PATH):
        # train if missing
        from backend.ml.train import train_and_save
        train_and_save()
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

model = load_model()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/health")
def health():
    return jsonify({"status": "ok"})

@app.route("/api/audio", methods=["POST"])
def process_audio():
    file = request.files.get("audio")
    if not file:
        return jsonify({"error": "no file"}), 400
    save_path = "temp_audio.wav"
    file.save(save_path)
    feats = extract_audio_features(save_path)
    os.remove(save_path)
    return jsonify(feats)

def explain(features, probs):
    age, mmse, moca, speech_speed, audio_energy = features
    explanations = []
    if mmse < 24:
        explanations.append("Low MMSE score")
    if moca < 26:
        explanations.append("Low MoCA score")
    if speech_speed < 80:
        explanations.append("Low speech speed detected")
    if audio_energy < 0.01:
        explanations.append("Low vocal energy observed")
    # top class
    cls = int(np.argmax(probs))
    label = ["Low", "Medium", "High"][cls]
    return label, explanations

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.json or {}

    age = float(data.get("age", 0))
    mmse = float(data.get("mmse", 0))
    moca = float(data.get("moca", 0))
    speech_speed = float(data.get("speech_speed", 0))
    audio_energy = float(data.get("audio_energy", 0))

    X = np.array([[age, mmse, moca, speech_speed, audio_energy]], dtype=float)
    y_pred, probs = model.predict(X)
    probs = probs[0].tolist()

    label, explanations = explain([age, mmse, moca, speech_speed, audio_energy], probs)

    return jsonify({
        "risk_label": label,
        "probabilities": {
            "low": probs[0],
            "medium": probs[1],
            "high": probs[2]
        },
        "explanations": explanations,
        "inputs_used": {
            "age": age, "mmse": mmse, "moca": moca,
            "speech_speed": speech_speed, "audio_energy": audio_energy
        }
    })

if __name__ == "__main__":
    app.run(debug=True)
