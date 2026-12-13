import csv
import os
import random
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from features import hands_to_numbers

DATASET = r"C:\Users\DELL\Downloads\isl-data\isl_dataset"
OUT = "data_kaggle.csv"     # separate file, so your own data stays safe
PER_CLASS = 200             # start small
FLIP = False
OUT = "data_kaggle_noflip.csv"             

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    num_hands=2,
)
detector = vision.HandLandmarker.create_from_options(options)

random.seed(42)
with open(OUT, "w", newline="") as f:
    writer = csv.writer(f)
    for label in sorted(os.listdir(DATASET)):
        folder = os.path.join(DATASET, label)
        if not os.path.isdir(folder) or not label.isalpha():
            continue                      # skip digits for now
        files = [n for n in os.listdir(folder) if n.lower().endswith((".jpg", ".jpeg", ".png"))]
        random.shuffle(files)

        tried, saved = 0, 0
        for name in files[:PER_CLASS]:
            image = cv2.imread(os.path.join(folder, name))
            if image is None:
                continue
            tried += 1
            if FLIP:
                image = cv2.flip(image, 1)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not result.hand_landmarks:
                continue
            writer.writerow([label.upper()] + hands_to_numbers(result))
            saved += 1
        print(f"{label}: kept {saved} of {tried}")