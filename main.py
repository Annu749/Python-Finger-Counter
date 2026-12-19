
import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Load hand detection model
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

detector = vision.HandLandmarker.create_from_options(options)

# Start webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect_for_video(
        mp_image, time.monotonic_ns() // 1000000
    )

    total = 0
    h, w, _ = frame.shape

    for i, hand in enumerate(result.hand_landmarks):

        fingers = []

        # Thumb
        label = result.handedness[i][0].category_name

        if label == "Right":
            fingers.append(hand[4].x < hand[3].x)
        else:
            fingers.append(hand[4].x > hand[3].x)

        # Other four fingers
        for tip in [8, 12, 16, 20]:
            fingers.append(hand[tip].y < hand[tip - 2].y)

        total += sum(fingers)

        # Draw landmarks
        for point in hand:
            x = int(point.x * w)
            y = int(point.y * h)

            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

    # Display finger count
    cv2.putText(
        frame, f"Fingers: {total}",
        (20, 60), cv2.FONT_HERSHEY_SIMPLEX,
        1.5, (0, 255, 0), 3
    )

    cv2.imshow("Finger Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
detector.close()
cv2.destroyAllWindows()
