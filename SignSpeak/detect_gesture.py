import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque

# Load model and labels
model = load_model("gesture_model.h5")
GESTURES = [line.strip() for line in open("gesture_labels.txt")]

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

pred_buffer = deque(maxlen=5)

cap = cv2.VideoCapture(1)

def extract_landmarks(img):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if not results.multi_hand_landmarks:
        return None

    lm = []
    for lm_point in results.multi_hand_landmarks[0].landmark:
        lm.append(lm_point.x)
        lm.append(lm_point.y)
        lm.append(lm_point.z)

    lm = np.array(lm)
    lm = (lm - lm.mean()) / lm.std()  # Normalize

    return lm

while True:
    ret, frame = cap.read()
    if not ret:
        break

    lm = extract_landmarks(frame)

    if lm is not None:
        pred = model.predict(np.array([lm]))[0]
        label = GESTURES[np.argmax(pred)]
        pred_buffer.append(label)

        # Majority vote
        final_pred = max(set(pred_buffer), key=pred_buffer.count)

        cv2.putText(frame, final_pred, (50, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

    cv2.imshow("Gesture Detection", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
