import os
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

dataset_path = "dataset"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

GESTURES = sorted(os.listdir(dataset_path))  # Auto read folders
print("GESTURES:", GESTURES)

X = []
y = []

def extract_landmarks(img):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if not results.multi_hand_landmarks:
        return None

    hand_landmarks = results.multi_hand_landmarks[0]

    lm = []
    for lm_point in hand_landmarks.landmark:
        lm.append(lm_point.x)
        lm.append(lm_point.y)
        lm.append(lm_point.z)

    lm = np.array(lm)

    # Normalize
    lm = (lm - lm.mean()) / lm.std()

    return lm

print("\nExtracting landmarks...")

for idx, gesture in enumerate(GESTURES):
    gesture_path = os.path.join(dataset_path, gesture)

    for img_name in os.listdir(gesture_path):
        img_path = os.path.join(gesture_path, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        lm = extract_landmarks(img)
        if lm is not None:
            X.append(lm)
            y.append(idx)

X = np.array(X)
y = to_categorical(np.array(y))

print("Dataset size:", X.shape, y.shape)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True)

# Build advanced model
model = Sequential([
    Dense(256, activation='relu', input_shape=(X.shape[1],)),
    Dropout(0.4),

    Dense(128, activation='relu'),
    Dropout(0.3),

    Dense(64, activation='relu'),
    Dropout(0.2),

    Dense(len(GESTURES), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("\nTraining model...")
history = model.fit(X_train, y_train, epochs=40, batch_size=32, validation_split=0.2)

# Evaluate
print("\nEvaluating on test data...")
y_pred = model.predict(X_test)
y_pred = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

print(classification_report(y_true, y_pred, target_names=GESTURES))

# Save model + gesture list
model.save("gesture_model.h5")

with open("gesture_labels.txt", "w") as f:
    for g in GESTURES:
        f.write(g + "\n")

print("\nModel Saved as gesture_model.h5")
print("Labels saved as gesture_labels.txt")
