import cv2
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

model = load_model("drowsiness_detection_model.h5")


def preprocess_frame(frame, img_size=(224, 224)):
    img = cv2.resize(frame, img_size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


cap = cv2.VideoCapture("sample111.mp4")

if not cap.isOpened():
    print("Error: Camera not accessible")
    exit()

THRESHOLD = 0.3

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img_array = preprocess_frame(frame)#function call kra hai

    prob = model.predict(img_array)[0][0]
    label = "Drowsy" if prob >= THRESHOLD else "Awake"

    color = (0, 0, 255) if label == "Drowsy" else (0, 255, 0)
    cv2.putText(frame, f"{label} ({prob:.2f})", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    # Show frame
    cv2.imshow("Drowsiness Detection", frame)

    # Quit with 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
ab
dekhio