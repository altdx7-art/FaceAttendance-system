import cv2
import numpy as np
from datetime import datetime
import os
from openpyxl import Workbook, load_workbook

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")
labels = np.load("labels.npy", allow_pickle=True).item()

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


file_name = "attendance.xlsx"
if not os.path.exists(file_name):
    wb = Workbook()
    ws = wb.active
    ws.append(["Student ID", "Name", "Date", "Time", "Status"])
    wb.save(file_name)

def mark_attendance(student_id, name):
    wb = load_workbook(file_name)
    ws = wb.active
    today = datetime.now().strftime("%Y-%m-%d")
    current_time = datetime.now().strftime("%H:%M:%S")
    for row in ws.iter_rows(values_only=True):
        if row[0] == student_id and row[2] == today:
            wb.close()
            return "(Already Marked)"
    ws.append([student_id, name, today, current_time, "Marked"])
    wb.save(file_name)
    wb.close()
    return "(Marked)"



cam = cv2.VideoCapture(0)

status_memory = {}

while True:
    ret, img = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.2, 5)

    for (x, y, w, h) in faces:
        id, conf = recognizer.predict(gray[y:y+h, x:x+w])
        if conf < 70:
            label = labels[id]
            parts = label.split("_")
            student_id = parts[0] if len(parts) > 1 else "NA"
            name = parts[-1]
            if student_id not in status_memory:
                status_memory[student_id] = mark_attendance(student_id, name)
            status = status_memory[student_id]
            color = (0,255,0) if status == "Marked" else (0,200,255)
        else:
            name = "Unknown"
            status = ""
            color = (0,0,255)
        cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
        cv2.putText(img, f"{name} {status}",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, color, 2)
    cv2.imshow("Face Attendance System", img)
    if cv2.waitKey(1) & 0xFF == 13: 
        break

cam.release()
cv2.destroyAllWindows()
