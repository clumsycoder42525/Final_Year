import cv2
from ultralytics import YOLO

model = YOLO('YOLOv8-HumanDetection-main/YOLOv8-HumanDetection-main/best.pt')
cap = cv2.VideoCapture("HUMANS.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run human detection on the frame with a confidence threshold of 0.5
    results = model(frame, conf=0.5, classes=0)

    # Manually draw bounding boxes with a reduced size
    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Get original bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()

            # Calculate the center of the bounding box
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # Reduce the width and height of the box (e.g., by 20%)
            reduced_width = int((x2 - x1) * 0.8)  # 80% of original width
            reduced_height = int((y2 - y1) * 0.8)  # 80% of original height

            # Calculate new, smaller coordinates
            new_x1 = center_x - reduced_width // 2
            new_y1 = center_y - reduced_height // 2
            new_x2 = center_x + reduced_width // 2
            new_y2 = center_y + reduced_height // 2

            # Draw the new, smaller rectangle
            cv2.rectangle(frame, (new_x1, new_y1), (new_x2, new_y2), (0, 255, 0), 2)

            # Optionally, get confidence score and class
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            # Display class name and confidence
            label = f'{model.names[cls]} {conf:.2f}'
            cv2.putText(frame, label, (new_x1, new_y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Show the frame with new, smaller bounding boxes
    cv2.imshow("Human Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # Press ESC to quit
        break

cap.release()
cv2.destroyAllWindows()