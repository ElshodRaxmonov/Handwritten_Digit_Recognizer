
import cv2
import numpy as np
import joblib
import mediapipe as mp
import time
from preprocess import preprocess_digit
from pathlib import Path

# Load trained digit model
ROOT = Path(__file__).resolve().parent.parent
model = joblib.load(ROOT / "models" / "digital_model.joblib")
print("Model loaded")

# Drawing canvas
canvas = np.zeros((280, 280), dtype=np.uint8)
previous_point = None
prediction = None
confidence = None

# MediaPipe Tasks configuration
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(ROOT / "models" / "hand_landmarker.task")
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)

# Camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils

with HandLandmarker.create_from_options(options) as landmarker:

    while True:
        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        # Convert camera frame to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = time.monotonic_ns() // 1_000_000

        results = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        if results.hand_landmarks:

            for hand_landmarks in results.hand_landmarks:

                # Draw hand skeleton
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                h, w, _ = frame.shape

                # Landmark 8 = index fingertip
                index_tip = hand_landmarks[8]
                index_pip = hand_landmarks[6]

                # Landmark 12 = middle fingertip
                middle_tip = hand_landmarks[12]
                middle_pip = hand_landmarks[10]

                index_up = index_tip.y < index_pip.y
                middle_up = middle_tip.y < middle_pip.y

                x = int(index_tip.x * w)
                y = int(index_tip.y * h)

                if index_up and not middle_up:

                    # Map fingertip to canvas coordinates
                    canvas_x = int(index_tip.x * 279)
                    canvas_y = int(index_tip.y * 279)

                    point = (canvas_x, canvas_y)

                    if previous_point is not None:
                        cv2.line(
                            canvas,
                            previous_point,
                            point,
                            255,
                            12
                        )

                    previous_point = point

                    cv2.circle(
                        frame,
                        (x, y),
                        10,
                        (0, 255, 0),
                        -1
                    )

                    cv2.putText(
                        frame,
                        "DRAWING",
                        (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )

                else:
                    previous_point = None

        else:
            previous_point = None
        # Create prediction panel
        panel = np.zeros((280, 280, 3), dtype=np.uint8)

        cv2.putText(
            panel,
            "PREDICTION",
            (35, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        if prediction is not None:
            cv2.putText(
                panel,
                str(prediction),
                (105, 165),
                cv2.FONT_HERSHEY_SIMPLEX,
                3,
                (0, 255, 0),
                5,
            )
            cv2.putText(
                panel,
                f"Confidence: {confidence:.1f}%",
                (35, 220),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
        else:
            cv2.putText(
                panel,
                "Draw a digit",
                (55, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (180, 180, 180),
                2,
            )

        cv2.imshow("Prediction", panel)
        cv2.imshow("Air Drawing", frame)
        cv2.imshow("Digit Canvas", canvas)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("c"):
            canvas[:] = 0
            previous_point = None
            print("Canvas cleared")

        elif key == ord("q"):
            break
        elif key == ord("p"):

            processed = preprocess_digit(canvas)

            if processed is not None:
                prediction = int(model.predict(processed)[0])

                probabilities = model.predict_proba(processed)[0]
                confidence = float(np.max(probabilities)) * 100

            else:
                prediction = None
                confidence = None

cap.release()
cv2.destroyAllWindows()
