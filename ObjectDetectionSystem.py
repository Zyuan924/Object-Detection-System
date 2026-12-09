
import cv2
from ultralytics import YOLO

# 1. Load the pretrained object detection model
model = YOLO("yolov8n.pt")

# 2. Connect to the webcam
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Camera not detected!")
    exit()

print("Object Recognition System Started")
print("Press Q to quit.")

# 3. Process live camera frames
while True:

    success, frame = camera.read()

    if not success:
        print("Unable to capture frame.")
        break

    # Reduce resolution for CPU performance
    frame = cv2.resize(frame, (640, 480))

    # 4. Detect objects
    results = model.predict(
        frame,
        imgsz=320,
        conf=0.40,
        verbose=False
    )

    # 5. Draw detection results
    output = results[0].plot()

    # 6. Display the result
    cv2.imshow("Object Recognition System", output)

    if cv2.waitKey(1) & 0xFF == ord("Q"):
        break

# 7. Release resources
camera.release()
cv2.destroyAllWindows()

print("System stopped.")
