import cv2
from ultralytics import YOLO

modle = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(0)


while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    results = modle(frame)
    annotated_frame = results[0].plot()
    cv2.imshow('YOLOv12 Detection', annotated_frame)
    # Выход по нажатию клавиши 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()