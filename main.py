from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
import math
from collections import deque

app = Flask(__name__)
cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands_model = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)

recent = deque(maxlen=7)
current_gesture = ""

def ext(lm, tip, lower):
    return lm[tip].y < lm[lower].y

def gen_frames():
    global current_gesture
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands_model.process(img_rgb)

        gesture = ""

        if results.multi_hand_landmarks:
            hands_list = results.multi_hand_landmarks
            handedness_list = results.multi_handedness

            for idx, hand in enumerate(hands_list):
                lm = hand.landmark
                label = handedness_list[idx].classification[0].label

                index = ext(lm, 8, 6)
                middle = ext(lm, 12, 10)
                ring = ext(lm, 16, 14)
                pinky = ext(lm, 20, 18)
                thumb = lm[4].x > lm[3].x if label=="Right" else lm[4].x < lm[3].x

                # ---------------- Gesture Logic ----------------
                if index and middle and ring and pinky and thumb:
                    gesture = "Four"
                elif index and middle and ring and pinky and not thumb:
                    gesture = "Stop"
                elif thumb and not index and not middle and not ring and not pinky:
                    gesture = "Thumbs Up"
                elif index and middle and not ring and not pinky:
                    gesture = "Peace"
                elif index and not middle and not ring and not pinky:
                    gesture = "Pointing"
                elif index and not middle and not ring and pinky:
                    gesture = "Rock"
                dist_thumb_index = math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y)
                if dist_thumb_index < 0.05:
                    gesture = "OK"
                if index and not middle and not ring and pinky and thumb:
                    gesture = "Spider Man"

            # Heart & Namaste (double hand)
            if len(hands_list) == 2:
                h1 = hands_list[0].landmark
                h2 = hands_list[1].landmark

                # Heart
                if abs(h1[8].x - h2[8].x) < 0.07 and abs(h1[12].x - h2[12].x) < 0.07:
                    gesture = "Heart"

                # Namaste
                h1_ext = all([h1[i].y < h1[i - 2].y for i in [8,12,16,20]])
                h2_ext = all([h2[i].y < h2[i - 2].y for i in [8,12,16,20]])
                h1_center_x = sum([lm.x for lm in h1])/21
                h2_center_x = sum([lm.x for lm in h2])/21
                if h1_ext and h2_ext and abs(h1_center_x - h2_center_x) < 0.08:
                    gesture = "Namaste"

        # ---------------- Stability ----------------
        recent.append(gesture)
        if recent.count(gesture) > 4 and gesture != "":
            current_gesture = gesture

        if results.multi_hand_landmarks:
            for hand in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ---------- Routes ----------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/gesture')
def gesture():
    return jsonify({'gesture': current_gesture})

if __name__ == "__main__":
    app.run(debug=True)
