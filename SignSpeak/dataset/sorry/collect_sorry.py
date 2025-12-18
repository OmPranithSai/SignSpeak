import cv2
import os

gesture = "sorry"
save_path = f"dataset/{gesture}"

# Create folder if not exists
if not os.path.exists(save_path):
    os.makedirs(save_path)

cap = cv2.VideoCapture(0)
count = 0

print("\n>>> SHOW the SORRY gesture")
print(">>> Press SPACE to capture images")
print(">>> Press q to quit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("SORRY Gesture Capture", frame)
    key = cv2.waitKey(1)

    # SPACE key → save image
    if key == 32:
        img_path = f"{save_path}/{count}.jpg"
        cv2.imwrite(img_path, frame)
        print(f"Saved: {img_path}")
        count += 1

    # q → quit
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
