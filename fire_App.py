import cv2
from tensorflow.keras.preprocessing import image
import numpy as np
from tensorflow.keras.models import load_model

model = load_model('Fire_Detection_model.h5')

def preprocess_frame(frame, img_size=(224, 224)):
    img = cv2.resize(frame, img_size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


cap = cv2.VideoCapture("sample_fire.mp4")
if not cap.isOpened():
    print("Error: Camera not accessible")
    exit()

THRESHOLD = 0.3
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 1
thickness = 2

while True:
    ret, frame = cap.read()
    if not ret:
        break

    input_frame = preprocess_frame(frame)
    prob = model.predict(input_frame)[0][0]
    label = "Fire Detected" if prob >= THRESHOLD else "Not Fire Detected"
    color = (0, 0, 255) if label == "Fire Detected" else (0, 255, 0)

    text = f"{label} ({prob * 100:.2f}%)"

    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)
    frame_width = frame.shape[1]
    x = (frame_width - text_width) // 2
    y = 50

    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness)
    cv2.imshow("Fire Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
