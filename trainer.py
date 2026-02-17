import cv2
import numpy as np
import os

recognizer = cv2.face.LBPHFaceRecognizer_create()
detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

faces = []
labels = []
label_map = {}
current_id = 0

for person in os.listdir("dataset"):
    label_map[current_id] = person
    for img in os.listdir(f"dataset/{person}"):
        image = cv2.imread(f"dataset/{person}/{img}", cv2.IMREAD_GRAYSCALE)
        faces.append(image)
        labels.append(current_id)
    current_id += 1

recognizer.train(faces, np.array(labels))
recognizer.save("trainer.yml")
np.save("labels.npy", label_map)

print("Training complete <3")

