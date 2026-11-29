import time
import pickle
import queue
import threading
import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector

from ui import render_ui

# 1. Load the Kaggle model
MODEL_PATH = "asl_mediapipe_rf.pkl"

try:
    with open(MODEL_PATH, "rb") as f:
        model_data = pickle.load(f)
        if isinstance(model_data, dict) and "model" in model_data:
            model = model_data["model"]
        else:
            model = model_data
    print("✓ Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1, detectionCon=0.8)

# 29-Class Alphabetical Mapping matching your dataset folders
labels_dict = {
    0: "A", 1: "B", 2: "C", 3: "D",
    4: "del",
    5: "E", 6: "F", 7: "G", 8: "H", 9: "I", 10: "J", 11: "K", 12: "L", 13: "M", 14: "N",
    15: "nothing",
    16: "O", 17: "P", 18: "Q", 19: "R", 20: "S",
    21: "space",
    22: "T", 23: "U", 24: "V", 25: "W", 26: "X", 27: "Y", 28: "Z"
}

WINDOW_NAME = "ASL Gesture Sentence Builder"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

current_word = ""
full_sentence = ""
last_prediction = ""
sign_start_time = None
HOLD_THRESHOLD = 1.0
just_committed_until = 0.0
prev_frame_time = time.perf_counter()
fps = 0.0
window_sized = False

tts_queue = queue.Queue()


def tts_worker():
    # pyttsx3's engine is a singleton; after the first runAndWait() later
    # words often stay silent. SAPI SpVoice on this thread speaks every word.
    pythoncom = None
    try:
        import pythoncom as _pythoncom
        import win32com.client
        pythoncom = _pythoncom
        pythoncom.CoInitialize()
        speaker = win32com.client.Dispatch("SAPI.SpVoice")
    except Exception as e:
        print(f"TTS unavailable: {e}")
        while True:
            item = tts_queue.get()
            tts_queue.task_done()
            if item is None:
                break
        return

    while True:
        word = tts_queue.get()
        if word is None:
            tts_queue.task_done()
            break
        try:
            speaker.Speak(str(word))
        except Exception as e:
            print(f"TTS error: {e}")
        tts_queue.task_done()

    try:
        pythoncom.CoUninitialize()
    except Exception:
        pass


threading.Thread(target=tts_worker, daemon=True).start()

print("=" * 60)
print("ASL Recognition Running with Bounding-Box Normalization...")
print("=" * 60)

while True:
    success, img = cap.read()
    if not success or img is None:
        break

    now_perf = time.perf_counter()
    dt = now_perf - prev_frame_time
    prev_frame_time = now_perf
    if dt > 0:
        inst_fps = 1.0 / dt
        fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)

    img = cv2.flip(img, 1)
    hands, _ = detector.findHands(img, draw=False)

    detected_sign = "nothing"
    confidence = 0.0
    top_predictions = []
    active_hand = None

    if hands:
        hand = hands[0]
        active_hand = hand
        lmList = hand["lmList"]  # 21 points (x, y, z)
        x_bbox, y_bbox, w_bbox, h_bbox = hand["bbox"]

        # Prevent division by zero if hand is too small
        w_bbox = max(w_bbox, 1)
        h_bbox = max(h_bbox, 1)

        data_aux = []

        # Minimum coordinates for bounding box shift
        min_x = min([lm[0] for lm in lmList])
        min_y = min([lm[1] for lm in lmList])

        # Bounding-Box Normalization (scales coordinates to roughly 0.0 - 1.0 range)
        for lm in lmList:
            norm_x = (lm[0] - min_x) / w_bbox
            norm_y = (lm[1] - min_y) / h_bbox
            norm_z = lm[2] / w_bbox  # Scale depth proportionally to hand width

            data_aux.append(norm_x)
            data_aux.append(norm_y)
            data_aux.append(norm_z)

        input_data = np.asarray(data_aux).reshape(1, -1)

        try:
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(input_data)[0]
                classes = model.classes_
                top_indices = np.argsort(probs)[::-1][:3]
                predicted_class = classes[top_indices[0]]
                for idx in top_indices:
                    cls = classes[idx]
                    if isinstance(cls, (int, np.integer)):
                        cls_label = labels_dict.get(int(cls), "nothing")
                    else:
                        cls_label = str(cls)
                    top_predictions.append((cls_label, float(probs[idx])))
                confidence = top_predictions[0][1] if top_predictions else 0.0
            else:
                prediction = model.predict(input_data)
                predicted_class = prediction[0]

            # Map predicted index or label directly
            if isinstance(predicted_class, (int, np.integer)):
                detected_sign = labels_dict.get(int(predicted_class), "nothing")
            else:
                detected_sign = str(predicted_class)

            if not top_predictions:
                top_predictions = [(detected_sign, 1.0)]
                confidence = 1.0
        except Exception as e:
            detected_sign = "nothing"
            confidence = 0.0
            top_predictions = []

    # --- Hold Timer Logic ---
    elapsed_time = 0.0
    progress = 0.0
    if detected_sign != "nothing":
        if detected_sign == last_prediction:
            elapsed_time = time.time() - sign_start_time
            progress = min(elapsed_time / HOLD_THRESHOLD, 1.0)

            if elapsed_time >= HOLD_THRESHOLD:
                if detected_sign == "space":
                    if current_word:
                        tts_queue.put(current_word)
                        full_sentence += current_word + " "
                        current_word = ""
                elif detected_sign == "del":
                    if current_word:
                        current_word = current_word[:-1]
                    elif full_sentence:
                        words = full_sentence.strip().split(" ")
                        full_sentence = " ".join(words[:-1]) + (" " if len(words) > 1 else "")
                else:
                    current_word += detected_sign

                sign_start_time = time.time()
                just_committed_until = time.time() + 0.45
        else:
            last_prediction = detected_sign
            sign_start_time = time.time()
    else:
        last_prediction = "nothing"
        sign_start_time = None

    # --- Modern UI Rendering ---
    display_frame = render_ui(
        raw_frame=img,
        hand=active_hand,
        detected_sign=detected_sign,
        confidence=confidence,
        top_predictions=top_predictions,
        hold_progress=progress,
        elapsed_time=elapsed_time,
        hold_threshold=HOLD_THRESHOLD,
        current_word=current_word,
        full_sentence=full_sentence,
        just_committed=(time.time() < just_committed_until),
        fps=fps,
    )

    if not window_sized:
        cv2.resizeWindow(WINDOW_NAME, display_frame.shape[1], display_frame.shape[0])
        window_sized = True

    cv2.imshow(WINDOW_NAME, display_frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord('q'), ord('Q'), 27):
        break

    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
        break

tts_queue.put(None)
cap.release()
cv2.destroyAllWindows()
print("App closed cleanly.")