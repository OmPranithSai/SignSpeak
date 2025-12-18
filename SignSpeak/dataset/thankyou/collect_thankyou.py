import cv2
import os

label = "thankyou"   # gesture name
save_path = f"dataset/{label}"
os.makedirs(save_path, exist_ok=True)

cap = cv2.VideoCapture(0)
print(f">>> Show the {label.upper()} gesture and press SPACE to capture images.")
print(">>> Press 'q' to quit.")

count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    cv2.imshow("Capture Window", frame)
    key = cv2.waitKey(1)

    if key == 32:  # SPACE KEY
        img_path = f"{save_path}/{count}.jpg"
        cv2.imwrite(img_path, frame)
        print(f"Captured {img_path}")
        count += 1

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
