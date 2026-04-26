import numpy as np
import pickle
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

def generate_synthetic(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.integers(50, 90, size=n)
    mmse = rng.integers(10, 30, size=n)
    moca = rng.integers(8, 30, size=n)
    speech_speed = rng.normal(100, 20, size=n)
    audio_energy = rng.normal(0.02, 0.01, size=n)

    # simple risk function
    risk = (
        (90 - age) * 0.0 +
        (30 - mmse) * 0.5 +
        (30 - moca) * 0.4 +
        (100 - speech_speed) * 0.02 +
        (0.02 - audio_energy) * 10.0
    )

    # labels: 0 low, 1 medium, 2 high
    y = np.digitize(risk, bins=[10, 20])
    X = np.column_stack([age, mmse, moca, speech_speed, audio_energy])
    return X, y

class SimpleModel:
    def __init__(self, weights, bias):
        self.w = weights
        self.b = bias

    def predict_proba(self, X):
        # linear score -> softmax
        z = X @ self.w + self.b
        # make 3-class logits by stacking simple transforms
        logits = np.column_stack([z, -z, z*0.5])
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        return probs

    def predict(self, X):
        probs = self.predict_proba(X)
        return probs.argmax(axis=1), probs

def train_and_save():
    X, y = generate_synthetic()
    # simple least squares to fit weights for one-vs-rest style
    # we fit a single linear score as proxy
    # w = (X^T X)^-1 X^T y
    XtX = X.T @ X + np.eye(X.shape[1]) * 1e-3
    w = np.linalg.inv(XtX) @ X.T @ y
    b = 0.0
    model = SimpleModel(w, b)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print("Model trained and saved to", MODEL_PATH)

if __name__ == "__main__":
    train_and_save()
