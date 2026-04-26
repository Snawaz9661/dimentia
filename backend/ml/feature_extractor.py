import librosa
import numpy as np
import cv2

def extract_audio_features(file_path):
    y, sr = librosa.load(file_path)
    duration = librosa.get_duration(y=y, sr=sr)
    energy = float(np.mean(librosa.feature.rms(y=y)))
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    return {
        "speech_speed": float(tempo),
        "audio_energy": float(energy),
        "speech_duration": float(duration)
    }

def extract_video_features(video_path):
    cap = cv2.VideoCapture(video_path)
    face_count = 0
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        face_count += len(faces)
    cap.release()
    return {"face_activity": face_count}
