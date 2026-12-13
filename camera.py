import cv2

camera = cv2.VideoCapture(0)   # 0 = your default webcam

while True:
    ok, frame = camera.read()  # grab one picture
    if not ok:
        print("Could not read from camera")
        break

    frame = cv2.flip(frame, 1)  # mirror it, like a selfie
    cv2.imshow("My Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):  # press q to quit
        break

camera.release()
cv2.destroyAllWindows()