# Explainable AI Dementia Screening (Audio-Enhanced)

This project is a Flask-based web app for early dementia risk screening with **Explainable AI (XAI)**.
It captures **voice data** from the browser, extracts features (speech speed, energy), and integrates them into prediction.

## Features
- Browser-based audio recording (Web MediaRecorder)
- Audio feature extraction (librosa)
- NumPy-based ML model (demo + retrain-ready)
- XAI: top contributing factors + audio explanations
- PDF/report-ready backend endpoints (extendable)

## Run locally
```
pip install -r requirements.txt
python -m backend.ml.train
python -m backend.start
```

Open http://127.0.0.1:8000

## Deploy (Render)
- Build: `pip install -r requirements.txt && python -m backend.ml.train`
- Start: `python -m backend.start`

## Notes
- This is a screening prototype, not a medical diagnosis tool.
