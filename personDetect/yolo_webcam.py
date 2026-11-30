import cv2
from ultralytics import YOLO

import csv
from datetime import datetime 


# load YOLO
model = YOLO("yolo11n.pt")

csv_file = open("detection_results.csv", "w", newline="")

writer = csv.writer(csv_file)

writer.writerow([
    "timestamp",
    "person_detected",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2"
])

# open the camera
camera = cv2.VideoCapture(0)

# make sure the camera opened 
if not camera.isOpened():
    print("Could not open camera.")
    csv_file.close()
    exit()
while True:
    success, frame = camera.read()

    if not success:
        print("Could not read camera.")
        break

    results = model(frame, conf=0.25, verbose=False)

    person_found = False

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        if class_id == 0:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            writer.writerow([
                datetime.now().isoformat(),
                True,
                confidence,
                x1,
                y1,
                x2,
                y2
            ])

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Person: {confidence:.2f}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            person_found = True

    if not person_found:
        writer.writerow([
            datetime.now().isoformat(),
            False,
            "",
            "",
            "",
            "",
            ""
        ])        
    cv2.imshow("YOLO Person Detection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q") or key == 27:
        break

camera.release()
cv2.destroyAllWindows()
csv_file.close()