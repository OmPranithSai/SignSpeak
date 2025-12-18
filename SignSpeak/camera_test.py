import cv2

cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Camera not detected!")
    exit()

print("Camera opened successfully.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame!")
        break

    cv2.imshow("Webcam Test - Press Q to exit", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
