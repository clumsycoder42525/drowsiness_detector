import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
import time

# Load trained model
model = load_model("drowsiness_detection_model.h5")
class_labels = ['Drowsy', 'Awake']

# Streamlit UI
st.set_page_config(page_title="Drowsiness Detector", layout="wide")

st.title("🚗 Real-Time Driver Drowsiness Detection (Simple Mode)")
st.markdown("This system monitors your eyes and posture. "
            "If **drowsiness or inappropriate body movement** is detected, "
            "an alert will be shown immediately.")

# Sidebar settings
st.sidebar.header("⚙️ Settings")
threshold = st.sidebar.slider("Confidence Threshold (Awake %)", 0.5, 0.9, 0.7, 0.05)
alert_frames = st.sidebar.slider("Frames Before Alert", 5, 50, 20, 5)

stframe = st.empty()  # placeholder for video
status_text = st.empty()
alert_placeholder = st.empty()

# Initialize
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

drowsy_counter = 0
last_alert_time = 0
ALERT_COOLDOWN = 5  # seconds

run = st.checkbox("Start Camera")
run = st.checkbox("Start Camera")
stop = st.checkbox("Stop Camera")   # 👈 new stop option

if run and not stop:
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or stop:   # 👈 stop ka condition yaha bhi
            st.warning("⚠️ Camera stopped")
            break

        # (baaki tera pura processing code yaha rahega)

        stframe.image(frame, channels="BGR")

    cap.release()


if run:
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.warning("⚠️ Camera not accessible")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        status = "No Face"
        prediction_conf = 0

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]

            eyes = eye_cascade.detectMultiScale(roi_gray)
            eyes = sorted(eyes, key=lambda ex: ex[2]*ex[3], reverse=True)[:2]

            for (ex, ey, ew, eh) in eyes:
                eye_roi = roi_color[ey:ey+eh, ex:ex+ew]
                final_image = cv2.resize(eye_roi, (224, 224))
                final_image = np.expand_dims(final_image, axis=0) / 255.0

                prediction = model.predict(final_image, verbose=0)[0][0]

                if prediction >= threshold:
                    predicted_class = 1  # Awake
                    prediction_conf = prediction
                else:
                    predicted_class = 0  # Drowsy
                    prediction_conf = 1 - prediction

                status = class_labels[predicted_class]

                color = (0, 255, 0) if status == "Awake" else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

                if status == "Drowsy":
                    drowsy_counter += 1
                else:
                    drowsy_counter = 0

        # Overlay text
        font = cv2.FONT_HERSHEY_SIMPLEX
        if status == "Drowsy":
            cv2.putText(frame, f"Drowsy ({prediction_conf*100:.1f}%)", (30, 50),
                        font, 1, (0, 0, 255), 2, cv2.LINE_AA)

            if drowsy_counter >= alert_frames:
                current_time = time.time()
                if current_time - last_alert_time > ALERT_COOLDOWN:
                    cv2.putText(frame, "🚨 ALERT! WAKE UP!", (100, 150),
                                font, 1.5, (0, 0, 255), 3, cv2.LINE_AA)
                    alert_placeholder.error("🚨 ALERT! Driver seems drowsy!")
                    last_alert_time = current_time

        elif status == "Awake":
            cv2.putText(frame, f"Awake ({prediction_conf*100:.1f}%)", (30, 50),
                        font, 1, (0, 255, 0), 2, cv2.LINE_AA)

        elif status == "No Face":
            cv2.putText(frame, "No Face Detected", (30, 50),
                        font, 1, (255, 255, 0), 2, cv2.LINE_AA)

        cv2.putText(frame, f"Drowsy Frames: {drowsy_counter}", (30, 100),
                    font, 0.8, (200, 200, 0), 2, cv2.LINE_AA)

        # Show on Streamlit
        stframe.image(frame, channels="BGR")

    cap.release()
