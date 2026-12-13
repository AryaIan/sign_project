import csv
import os
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
LABELS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
          "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]
FILE = "data_isl.csv"
SAMPLES_PER_TAKE = 200   # rows saved each time you start a recording
COUNTDOWN = 3            # seconds to get ready

counts = {label: 0 for label in LABELS}
if os.path.exists(FILE):
    with open(FILE) as f:
        for row in csv.reader(f):
            if row and row[0] in counts:
                counts[row[0]] += 1

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    num_hands=2,
)
detector = vision.HandLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0)

state = "idle"        # idle -> countdown -> recording -> idle
current_label = None
countdown_end = 0
saved_this_take = 0

while True:
    ok, frame = camera.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(image)

    numbers = [0.0] * 84
    height, width, _ = frame.shape
    for hand, side in zip(result.hand_landmarks, result.handedness):
        offset = 0 if side[0].category_name == "Left" else 42
        for i, point in enumerate(hand):
            numbers[offset + i * 2] = point.x
            numbers[offset + i * 2 + 1] = point.y
            cv2.circle(frame, (int(point.x * width), int(point.y * height)), 5, (0, 255, 0), -1)
    hands_seen = len(result.hand_landmarks)

    # --- the state machine: what the program is doing right now ---
    if state == "countdown":
        left = countdown_end - time.time()
        if left <= 0:
            state = "recording"
            saved_this_take = 0
        else:
            message = f"Get ready for {current_label}: {left:.1f}"
    if state == "recording":
        if hands_seen > 0:
            with open(FILE, "a", newline="") as f:
                csv.writer(f).writerow([current_label] + numbers)
            counts[current_label] += 1
            saved_this_take += 1
        message = f"RECORDING {current_label}: {saved_this_take}/{SAMPLES_PER_TAKE}"
        if saved_this_take >= SAMPLES_PER_TAKE:
            state = "idle"
    if state == "idle":
        message = "Press a letter key (a-f) to start. "

    status = "  ".join(f"{label}:{counts[label]}" for label in LABELS)
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(frame, f"Hands: {hands_seen}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.putText(frame, message, (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imshow("Collect ISL Data", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 9:   # Tab key quits (9 is Tab's key code)
        break
    if key == 27:   # Esc cancels the current recording
        state = "idle"
    if state == "idle" and key != 255 and chr(key).upper() in LABELS:
        current_label = chr(key).upper()
        countdown_end = time.time() + COUNTDOWN
        state = "countdown"

camera.release()
cv2.destroyAllWindows()