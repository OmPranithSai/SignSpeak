import cv2
import os
import mediapipe as mp

gesture = "i_love_you"
save_path = f"dataset/{gesture}"

if not os.path.exists(save_path):
    os.makedirs(save_path)

cap = cv2.VideoCapture(0)

count = 0
print(f"\n>>> Show the {gesture.upper()} gesture and press SPACE to capture images.")
print(">>> Press 'q' to quit.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Capture", frame)

    key = cv2.waitKey(1)

    # SPACE pressed → save image
    if key == 32:  
        img_path = f"{save_path}/{count}.jpg"
        cv2.imwrite(img_path, frame)
        print(f"Saved {img_path}")
        count += 1

    # Press q → quit
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
