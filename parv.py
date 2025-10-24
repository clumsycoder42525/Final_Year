import cv2
import time

def test_webcam(index):
    print(f"Testing camera index {index}...")
    cap = cv2.VideoCapture(index)

    # Wait a moment for the camera to initialize
    time.sleep(2)

    if not cap.isOpened():
        print(f"ERROR: Could not open video stream or file at index {index}.")
        return False

    ret, frame = cap.read()
    cap.release()

    if ret:
        print(f"SUCCESS: Camera at index {index} opened and frame read successfully.")
        return True
    else:
        print(f"ERROR: Camera opened but failed to read a frame at index {index}.")
        return False

# Try common indices
if test_webcam(0):
    print("Use 0 in Streamlit.")
elif test_webcam(1):
    print("Use 1 in Streamlit.")
elif test_webcam(2):
    print("Use 2 in Streamlit.")
else:
    print("No working webcam found at indices 0, 1, or 2.")