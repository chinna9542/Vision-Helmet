import cv2
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO('/Users/lakshminarayanareddy/Downloads/train16/weights/best.pt')  # Update with your model path

# Open video source (0 for webcam, or replace with video file path)
cap = cv2.VideoCapture(0)  # Use "video.mp4" for a saved video

if not cap.isOpened():
    print("Error: Could not open video source.")
    exit()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLOv8 inference on the frame
    results = model([frame])  # Convert frame to a list

    # Draw bounding boxes and labels on the frame
    for r in results:
        for box, conf, cls in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.cls):
            x1, y1, x2, y2 = map(int, box[:4])  # Convert to integers
            label = f"{model.names[int(cls)]} {conf:.2f}"  # Class name + confidence score
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Add label text
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Show the frame with detections
    cv2.imshow("YOLOv8 Object Detection", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()