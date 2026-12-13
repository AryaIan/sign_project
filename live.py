from collections import deque, Counter
import cv2
import joblib
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from features import hands_to_numbers, normalize_row

model = joblib.load("isl_model.joblib")

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    num_hands=2,
)
detector = vision.HandLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0)
recent = deque(maxlen=10)   # remembers only the last 10 guesses

while True:
    ok, frame = camera.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(image)

    height, width, _ = frame.shape
    for hand in result.hand_landmarks:
        for point in hand:
            cv2.circle(frame, (int(point.x * width), int(point.y * height)), 5, (0, 255, 0), -1)

    shown = "No hand"
    if result.hand_landmarks:
        features = normalize_row(hands_to_numbers(result)).reshape(1, -1)
        probabilities = model.predict_proba(features)[0]
        best = probabilities.argmax()
        guess = model.classes_[best] if probabilities[best] >= 0.6 else "?"

        recent.append(guess)
        shown = Counter(recent).most_common(1)[0][0]   # the majority vote

        top3 = probabilities.argsort()[::-1][:3]
        for n, idx in enumerate(top3):
            cv2.putText(frame, f"{model.classes_[idx]}: {probabilities[idx]:.0%}", (10, 110 + n * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    else:
        recent.clear()   # hands left, so forget old guesses

    cv2.putText(frame, shown, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    cv2.putText(frame, f"Hands: {len(result.hand_landmarks)}", (400, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imshow("ISL Live", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()