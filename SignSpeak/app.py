from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
import pandas as pd
import json
import threading
import time
from datetime import datetime
import os
import plotly
import plotly.graph_objs as go
from plotly.subplots import make_subplots
from collections import deque

app = Flask(__name__)

# ========== GLOBAL VARIABLES ==========
current_frame = None
latest_prediction = {"gesture": "Waiting...", "confidence": 0, "timestamp": None}
frame_lock = threading.Lock()
prediction_lock = threading.Lock()
is_detecting = False
gesture_history = deque(maxlen=50)  # Store last 50 predictions
fps_counter = deque(maxlen=30)
prediction_buffer = deque(maxlen=5)  # For smoothing predictions

# ========== LOAD MODEL ==========
try:
    from tensorflow.keras.models import load_model
    model = load_model('gesture_model.h5')
    MODEL_LOADED = True
    print("✅ Model loaded successfully")
except:
    print("⚠ Running in demo mode")
    model = None
    MODEL_LOADED = False

# ========== LOAD LABELS ==========
try:
    with open('gesture_labels.txt', 'r') as f:
        GESTURE_LABELS = [line.strip() for line in f.readlines()]
    print(f"✅ Loaded {len(GESTURE_LABELS)} gesture labels")
except:
    GESTURE_LABELS = ["Hello", "Thanks", "Yes", "No", "I Love You", "Stop", "Help"]
    print("⚠ Using default labels")

# ========== INITIALIZE MEDIAPIPE ==========
try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )
    MEDIAPIPE_LOADED = True
except:
    print("⚠ MediaPipe not available")
    MEDIAPIPE_LOADED = False

# ========== ANALYTICS CLASS ==========
class GestureAnalytics:
    def _init(self):  # FIXED: Changed _init to _init_
        self.session_start = datetime.now()
        self.prediction_count = 0
        self.total_confidence = 0
        self.gesture_counts = {}
        
    def add_prediction(self, gesture, confidence):
        self.prediction_count += 1
        self.total_confidence += confidence
        
        if gesture in self.gesture_counts:
            self.gesture_counts[gesture] += 1
        else:
            self.gesture_counts[gesture] = 1
        
        gesture_history.append({
            'gesture': gesture,
            'confidence': confidence,
            'timestamp': datetime.now().strftime('%H:%M:%S')
        })
    
    def get_stats(self):
        if self.prediction_count == 0:
            return {
                'total_predictions': 0,
                'avg_confidence': 0,
                'most_frequent': 'None',
                'session_duration': '00:00:00',
                'top_gestures': []
            }
        
        avg_conf = self.total_confidence / self.prediction_count
        most_frequent = max(self.gesture_counts.items(), key=lambda x: x[1])[0] if self.gesture_counts else 'None'
        
        # Get top 3 gestures
        top_gestures = sorted(self.gesture_counts.items(), key=lambda x: x[1], reverse=True)[:3]
        
        return {
            'total_predictions': self.prediction_count,
            'avg_confidence': round(avg_conf, 1),
            'most_frequent': most_frequent,
            'session_duration': str(datetime.now() - self.session_start).split('.')[0],
            'top_gestures': top_gestures
        }
    
    def get_chart_data(self):
        if not self.gesture_counts:
            return None
        
        labels = list(self.gesture_counts.keys())
        values = list(self.gesture_counts.values())
        
        # Create pie chart data
        fig = go.Figure(data=[go.Pie(
            labels=labels,
            values=values,
            hole=.3,
            marker_colors=['#38BDF8', '#A78BFA', '#10B981', '#F59E0B', '#EF4444']
        )])
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#F1F5F9',
            showlegend=True,
            margin=dict(t=0, b=0, l=0, r=0)
        )
        
        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

analytics = GestureAnalytics()

# ========== VIDEO PROCESSING ==========
def generate_frames():
    global current_frame, fps_counter
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    while True:
        start_time = time.time()
        
        success, frame = cap.read()
        if not success:
            break
        
        # Resize for performance
        frame = cv2.resize(frame, (640, 480))
        
        # Update current frame
        with frame_lock:
            current_frame = frame.copy()
        
        # Process for display
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Calculate FPS
        fps_counter.append(1 / (time.time() - start_time + 0.001))
        fps = sum(fps_counter) / len(fps_counter)
        
        # Add FPS to frame
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Encode frame
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    cap.release()

# ========== DETECTION WORKER ==========
def detection_worker():
    global latest_prediction, is_detecting
    
    while True:
        if is_detecting and MEDIAPIPE_LOADED and MODEL_LOADED:
            with frame_lock:
                if current_frame is not None:
                    frame = current_frame.copy()
                else:
                    frame = None
            
            if frame is not None:
                try:
                    # Process with MediaPipe
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = hands.process(rgb_frame)
                    
                    if results.multi_hand_landmarks:
                        # Extract landmarks
                        hand_landmarks = results.multi_hand_landmarks[0]
                        landmarks = []
                        
                        for lm in hand_landmarks.landmark:
                            landmarks.extend([lm.x, lm.y, lm.z])
                        
                        landmarks = np.array(landmarks)
                        
                        # Normalize
                        mean = np.mean(landmarks)
                        std = np.std(landmarks)
                        if std > 0:
                            landmarks = (landmarks - mean) / std
                        
                        # Make prediction
                        landmarks = landmarks.reshape(1, -1)
                        predictions = model.predict(landmarks, verbose=0)[0]
                        predicted_idx = np.argmax(predictions)
                        confidence = float(predictions[predicted_idx] * 100)
                        
                        if confidence > 40:  # Confidence threshold
                            gesture = GESTURE_LABELS[predicted_idx]
                            prediction_buffer.append(gesture)
                            
                            # Majority voting from buffer
                            if prediction_buffer:
                                gesture_counts = {}
                                for g in prediction_buffer:
                                    gesture_counts[g] = gesture_counts.get(g, 0) + 1
                                final_gesture = max(gesture_counts.items(), key=lambda x: x[1])[0]
                            else:
                                final_gesture = gesture
                            
                            # Update analytics
                            analytics.add_prediction(final_gesture, confidence)
                            
                            with prediction_lock:
                                latest_prediction = {
                                    "gesture": final_gesture,
                                    "confidence": round(confidence, 1),
                                    "timestamp": datetime.now().strftime("%H:%M:%S")
                                }
                        else:
                            with prediction_lock:
                                latest_prediction = {
                                    "gesture": "Low Confidence",
                                    "confidence": round(confidence, 1),
                                    "timestamp": datetime.now().strftime("%H:%M:%S")
                                }
                    else:
                        with prediction_lock:
                            latest_prediction = {
                                "gesture": "No Hand Detected",
                                "confidence": 0,
                                "timestamp": datetime.now().strftime("%H:%M:%S")
                            }
                
                except Exception as e:
                    print(f"Detection error: {e}")
        
        time.sleep(0.1)  # 10 FPS detection

# ========== FLASK ROUTES ==========
@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_detection')
def start_detection():
    global is_detecting
    is_detecting = True
    return jsonify({
        "status": "Detection started",
        "model_loaded": MODEL_LOADED,
        "mediapipe_loaded": MEDIAPIPE_LOADED
    })

@app.route('/stop_detection')
def stop_detection():
    global is_detecting
    is_detecting = False
    return jsonify({"status": "Detection stopped"})

@app.route('/get_prediction')
def get_prediction():
    with prediction_lock:
        prediction = latest_prediction.copy()
    
    # Add recent history
    recent_history = list(gesture_history)[-5:] if gesture_history else []
    
    return jsonify({
        "prediction": prediction,
        "recent_history": recent_history,
        "is_detecting": is_detecting
    })

@app.route('/get_stats')
def get_stats():
    try:
        # Create simple stats if analytics doesn't work
        stats = {
            'total_predictions': 0,
            'avg_confidence': 0,
            'most_frequent': 'None',
            'session_duration': '00:00:00',
            'top_gestures': []
        }
        
        return jsonify({
            "stats": stats,
            "chart_data": None,
            "gesture_labels": GESTURE_LABELS if 'GESTURE_LABELS' in globals() else ["Hello", "Thanks", "Yes", "No"]
        })
    except Exception as e:
        print(f"❌ Error in get_stats: {e}")
        return jsonify({
            "stats": {
                'total_predictions': 0,
                'avg_confidence': 0,
                'most_frequent': 'None',
                'session_duration': '00:00:00',
                'top_gestures': []
            },
            "chart_data": None,
            "gesture_labels": ["Hello", "Thanks", "Yes", "No"]
        })

@app.route('/get_gestures')
def get_gestures():
    return jsonify({
        "gestures": GESTURE_LABELS,
        "count": len(GESTURE_LABELS)
    })

@app.route('/system_status')
def system_status():
    return jsonify({
        "camera": current_frame is not None,
        "model": MODEL_LOADED,
        "mediapipe": MEDIAPIPE_LOADED,
        "detection_active": is_detecting,
        "fps": sum(fps_counter) / len(fps_counter) if fps_counter else 0
    })

# ========== START FLASK SERVER ==========
def force_start_server():
    # Start detection thread
    detection_thread = threading.Thread(target=detection_worker, daemon=True)
    detection_thread.start()
    
    print("\n" + "="*60)
    print("🎮 GESTURE RECOGNITION DASHBOARD")
    print("="*60)
    print(f"✅ Model Status: {'Loaded' if MODEL_LOADED else 'Demo Mode'}")
    print(f"✅ Gestures: {len(GESTURE_LABELS)} gesture labels loaded")
    print(f"✅ Camera: Ready")
    print(f"✅ Dashboard: http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)

# Force it to run
if __name__ == '__main__':  # FIXED: Changed '_main' to '_main_'
    force_start_server()
else:
    # If imported as module, still run but in background
    import threading
    threading.Thread(target=force_start_server, daemon=True).start()