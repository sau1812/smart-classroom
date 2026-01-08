from flask import Flask, render_template, Response
import cv2
import math
from ultralytics import YOLO
import threading
import winsound
import time

app = Flask(__name__)

# --- CONFIGURATION ---
# Use 0 for Webcam, or a filename for video
VIDEO_SOURCE = "./demo_3.mp4"
# Logic Constants
STANDING_RATIO = 1.6
GAZE_SENSITIVITY = 2.0
MOVEMENT_LIMIT = 50
ALARM_COOLDOWN = 1.5

# Global Variables
last_alarm_time = 0
lock = threading.Lock()

# Load Models Once
print("Loading AI Models...")
pose_model = YOLO('yolov8n-pose.pt')
obj_model = YOLO('yolov8n.pt')

def trigger_alarm():
    global last_alarm_time
    current_time = time.time()
    if current_time - last_alarm_time > ALARM_COOLDOWN:
        last_alarm_time = current_time
        threading.Thread(target=lambda: winsound.Beep(1000, 400)).start()

def get_dist(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def check_head_rotation(keypoints):
    nose = keypoints[0][:2]
    l_ear = keypoints[3][:2]
    r_ear = keypoints[4][:2]
    nose_conf = keypoints[0][2]
    l_ear_conf = keypoints[3][2]
    r_ear_conf = keypoints[4][2]

    if nose_conf < 0.6: return "LOOKING BACK"
    if l_ear_conf < 0.4 and r_ear_conf > 0.6: return "LOOKING RIGHT"
    if r_ear_conf < 0.4 and l_ear_conf > 0.6: return "LOOKING LEFT"

    if l_ear_conf > 0.5 and r_ear_conf > 0.5:
        dist_l = get_dist(nose, l_ear)
        dist_r = get_dist(nose, r_ear)
        if dist_r == 0: dist_r = 0.001
        if dist_l == 0: dist_l = 0.001
        ratio = dist_l / dist_r

        if ratio > GAZE_SENSITIVITY: return "LOOKING RIGHT"
        elif ratio < (1 / GAZE_SENSITIVITY): return "LOOKING LEFT"
    
    return "FOCUSED"

def generate_frames():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    student_motion_history = {}

    while True:
        success, frame = cap.read()
        if not success:
            break

        # Resize for better web streaming performance
        frame = cv2.resize(frame, (1280, 720))
        alert_active = False

        # 1. Object Detection
        obj_results = obj_model(frame, classes=[67, 73], verbose=False)
        prohibited_zones = []
        for r in obj_results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                if float(box.conf[0]) > 0.4:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    cv2.putText(frame, "DEVICE", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 3)
                    prohibited_zones.append((x1, y1, x2, y2))
                    alert_active = True

        # 2. Pose & Behavior
        pose_results = pose_model.track(frame, persist=True, verbose=False)
        if pose_results[0].boxes.id is not None:
            boxes = pose_results[0].boxes.xyxy.cpu().numpy()
            keypoints = pose_results[0].keypoints.data.cpu().numpy()
            track_ids = pose_results[0].boxes.id.int().cpu().tolist()

            for i, track_id in enumerate(track_ids):
                x1, y1, x2, y2 = map(int, boxes[i])
                w, h = x2 - x1, y2 - y1
                
                # Supervisor Check
                if (h / w) > STANDING_RATIO:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                    cv2.putText(frame, "SUPERVISOR", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                    continue

                # Student Checks
                status_color = (0, 255, 0)
                status_text = "FOCUSED"
                nose_x, nose_y, nose_conf = keypoints[i][0]

                # Head Rotation
                head_status = check_head_rotation(keypoints[i])
                if head_status != "FOCUSED":
                    status_text = f"ALERT: {head_status}"
                    status_color = (0, 0, 255)
                    alert_active = True

                # Movement Speed
                if nose_conf > 0.5:
                    if track_id in student_motion_history:
                        prev_x, prev_y = student_motion_history[track_id]
                        speed = math.sqrt((nose_x - prev_x)**2 + (nose_y - prev_y)**2)
                        if speed > MOVEMENT_LIMIT:
                            status_text = "ALERT: MOVEMENT"
                            status_color = (0, 0, 255)
                            alert_active = True
                    student_motion_history[track_id] = (nose_x, nose_y)

                cv2.rectangle(frame, (x1, y1), (x2, y2), status_color, 2)
                cv2.putText(frame, f"ID {track_id}: {status_text}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        if alert_active:
            trigger_alarm()
            cv2.putText(frame, "!!! VIOLATION !!!", (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)

        # Encode the frame into JPEG format for the web
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        # Yield the frame in a standard multipart response (MJPEG stream)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)