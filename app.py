import cv2
from ultralytics import YOLO
import time
from playsound import playsound
import os
import threading  # Threading library import kiya

# Set the path to your downloaded audio file
ALERT_SOUND_FILE = 'siren-alert-96052.mp3'

# Load the YOLO model
model = YOLO('YOLOv8-HumanDetection-main/YOLOv8-HumanDetection-main/best.pt')

cap = cv2.VideoCapture(0)

# Variables to manage visual and voice alerts
visual_alert_until = 0
voice_alert_until = 0
alert_interval = 5  # Voice alert will play every 5 seconds

# A function to play the sound
def play_alert_sound():
    try:
        playsound(ALERT_SOUND_FILE)
    except Exception as e:
        print(f"Error playing sound: {e}")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection
    results = model(frame, conf=0.5)

    # Check if a human is detected
    human_detected = False
    if len(results[0].boxes) > 0:
        human_detected = True

    # Draw bounding boxes and hide confidence score
    annotated_frame = results[0].plot(conf=False)

    # If human is detected, update alert display times
    if human_detected:
        visual_alert_until = time.time() + 2  # Show text for 2 seconds

        # Play voice alert if enough time has passed
        current_time = time.time()
        if current_time > voice_alert_until:
            # Create a new thread to play the sound
            sound_thread = threading.Thread(target=play_alert_sound)
            sound_thread.start()
            voice_alert_until = current_time + alert_interval

    # Display the red alert text on the screen
    if time.time() < visual_alert_until:
        h, w, _ = annotated_frame.shape
        text = "HUMAN DETECTED"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.5
        font_thickness = 3
        text_size, _ = cv2.getTextSize(text, font, font_scale, font_thickness)
        text_x = (w - text_size[0]) // 2
        text_y = 50

        cv2.putText(annotated_frame, text, (text_x, text_y), font, font_scale, (0, 0, 255), font_thickness, cv2.LINE_AA)

    # Show the final frame
    cv2.imshow("Drone Feed Monitoring", annotated_frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()