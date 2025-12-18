import cv2
import os

GESTURE_NAME = "hello"
SAVE_DIR = f"dataset/{GESTURE_NAME}"

os.makedirs(SAVE_DIR, exist_ok=True)

cap = cv2.VideoCapture(0)

count = 0
print(">>> Show the HELLO gesture and press SPACE to capture images.")
print(">>> Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.putText(frame, "Perform HELLO gesture", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Capture - HELLO", frame)

    key = cv2.waitKey(1)

    if key == ord(' '):        # SPACE = capture image
        img_path = os.path.join(SAVE_DIR, f"{count}.jpg")
        cv2.imwrite(img_path, frame)
        print(f"Captured {img_path}")
        count += 1

    elif key == ord('q'):      # Q = quit
        break

cap.release()
cv2.destroyAllWindows()
