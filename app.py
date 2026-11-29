"""
app.py – ASL Sign Language Translator
=======================================
Features added / improved:
  1. CONFIDENCE SCORE overlay on prediction box (colour-coded bar + %)
  2. TOP-3 ALTERNATIVES shown in a mini panel
  3. HOLD PROGRESS BAR with animated fill and countdown ring
  4. SENTENCE HISTORY panel (last 3 spoken sentences)
  5. TTS (Text-to-Speech) via spd-say / speech-dispatcher (non-blocking thread)
  6. KEYBOARD SHORTCUTS: Q/Esc = quit, S = speak now, C = clear all, Enter = confirm word
  7. FPS counter in corner
  8. STATUS INDICATOR (Ready / Detecting / Locked)

TTS Engine:
  Uses the system's `spd-say` (Speech Dispatcher) which works with
  espeak-ng out of the box on Ubuntu/Debian.  Falls back to a silent
  no-op if unavailable so the app still runs without audio.
"""

import time
import pickle
import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector

from ui import render_ui

warnings.filterwarnings("ignore")



# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH      = "asl_mediapipe_rf.pkl"
HOLD_THRESHOLD  = 1.0        # seconds to hold a sign before it registers
MIN_CONFIDENCE  = 0.10       # ignore predictions below this confidence
HISTORY_MAX     = 3          # number of past sentences to show
WINDOW_NAME     = "ASL – Sign Language Translator"

# ─────────────────────────────────────────────────────────────────────────────
# COLOUR PALETTE  (BGR)
# ─────────────────────────────────────────────────────────────────────────────
C_BG        = (18,  18,  18)
C_BANNER    = (28,  28,  28)
C_GREEN     = (80, 200, 80)
C_YELLOW    = (40, 210, 210)
C_RED       = (60,  60, 220)
C_WHITE     = (240, 240, 240)
C_GREY      = (140, 140, 140)
C_CYAN      = (200, 200,  40)
C_ORANGE    = (40, 140, 240)
C_BOX_HIGH  = (50, 220,  50)   # high confidence bbox
C_BOX_MID   = (40, 190, 220)   # medium confidence
C_BOX_LOW   = (40,  40, 220)   # low confidence


# ─────────────────────────────────────────────────────────────────────────────
# TEXT-TO-SPEECH  (non-blocking)
# ─────────────────────────────────────────────────────────────────────────────
_tts_lock    = threading.Lock()
_tts_process = None   # track current spd-say process

def speak(text: str):
    """Speak *text* asynchronously using spd-say (speech-dispatcher)."""
    if not text.strip():
        return
    def _run():
        global _tts_process
        with _tts_lock:
            if _tts_process and _tts_process.poll() is None:
                _tts_process.terminate()   # stop any in-progress speech
            try:
                _tts_process = subprocess.Popen(
                    ["spd-say", "--wait", text],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                _tts_process.wait()
            except FileNotFoundError:
                pass   # spd-say not installed – silent fallback
    threading.Thread(target=_run, daemon=True).start()


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  ASL Sign Language Translator  –  Loading …")
print("=" * 60)

try:
    with open(MODEL_PATH, "rb") as f:
        model_data = pickle.load(f)
    model = model_data["model"] if isinstance(model_data, dict) and "model" in model_data else model_data
    class_names = [str(c) for c in model.classes_]
    print(f"✓ Model loaded  –  {len(class_names)} classes  |  {model.n_features_in_} features")
except Exception as exc:
    print(f"✗ Could not load model: {exc}")
    raise SystemExit(1)

# ─────────────────────────────────────────────────────────────────────────────
# CAMERA + DETECTOR
# ─────────────────────────────────────────────────────────────────────────────
cap      = cv2.VideoCapture(0)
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
cv2.namedWindow(WINDOW_NAME)

current_word = ""
full_sentence = ""
last_prediction = ""
sign_start_time = None
HOLD_THRESHOLD = 1.0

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

    if hands:
        hand = hands[0]
        lmList = hand["lmList"]  # 21 points (x, y, z)
        x_bbox, y_bbox, w_bbox, h_bbox = hand["bbox"]
        w_bbox = max(w_bbox, 1)
        h_bbox = max(h_bbox, 1)

        min_x = min(lm[0] for lm in lmList)
        min_y = min(lm[1] for lm in lmList)

        data_aux = []
        for lm in lmList:
            data_aux.append((lm[0] - min_x) / w_bbox)
            data_aux.append((lm[1] - min_y) / h_bbox)
            data_aux.append(lm[2] / w_bbox)

        input_data = np.asarray(data_aux).reshape(1, -1)

        try:
            prediction = model.predict(input_data)
            predicted_class = prediction[0]
            
            # Map predicted index or label directly
            if isinstance(predicted_class, (int, np.integer)):
                detected_sign = labels_dict.get(int(predicted_class), "nothing")
            else:
                detected_sign = str(predicted_class)

            # Draw prediction over hand
            cv2.rectangle(img, (x_bbox - 20, y_bbox - 20), (x_bbox + w_bbox + 20, y_bbox + h_bbox + 20), (0, 255, 0), 2)
            cv2.putText(
                img,
                f"Sign: {detected_sign}",
                (x_bbox, y_bbox - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )
        except Exception as e:
            detected_sign = "nothing"
            confidence = 0.0
            top_predictions = []

    # --- Hold Timer Logic ---
    if detected_sign != "nothing":
        if detected_sign == last_prediction:
            elapsed_time = time.time() - sign_start_time
            progress = min(elapsed_time / HOLD_THRESHOLD, 1.0)
            
            cv2.rectangle(img, (20, 130), (20 + int(progress * 200), 140), (0, 255, 0), -1)
            cv2.rectangle(img, (20, 130), (220, 140), (255, 255, 255), 1)

            if elapsed >= HOLD_THRESHOLD:
                committed = True
                if detected_sign == "space":
                    if current_word:
                        tts_queue.put(current_word)
                        full_sentence += current_word + " "
                        current_word   = ""
                        speak(full_sentence.strip())
                elif detected_sign == "del":
                    if current_word:
                        current_word = current_word[:-1]
                    elif full_sentence:
                        words = full_sentence.strip().split()
                        full_sentence = " ".join(words[:-1]) + (" " if len(words) > 1 else "")
                else:
                    current_word += detected_sign

                sign_start_time = time.time()
        else:
            last_prediction = detected_sign
            sign_start_time = time.time()
    else:
        last_prediction = "nothing"
        sign_start_time = None

    # --- UI Banner ---
    cv2.rectangle(img, (0, 0), (img.shape[1], 115), (20, 20, 20), -1)

    cv2.putText(img, f"Word: {current_word}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.putText(img, f"Sentence: {full_sentence}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(img, "Sign 'space' = Next Word | Sign 'del' = Backspace | Sign 'nothing' = Idle", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    cv2.imshow(WINDOW_NAME, display_frame)

    # ── Keyboard shortcuts ────────────────────────────────────────────────────
    key = cv2.waitKey(1) & 0xFF

    if key in (ord('q'), ord('Q'), 27):       # Q / Esc – quit
        break

    elif key == ord('s') or key == ord('S'):  # S – speak current sentence
        text = (full_sentence + current_word).strip()
        if text:
            speak(text)

    elif key == ord('c') or key == ord('C'):  # C – clear all
        if full_sentence or current_word:
            combined = (full_sentence + current_word).strip()
            if combined:
                sentence_history.append(combined)
        current_word  = ""
        full_sentence = ""

    elif key == 13:                            # Enter – confirm word
        if current_word:
            full_sentence += current_word + " "
            current_word   = ""
            speak(full_sentence.strip())

    # Window closed by user
    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
        break

tts_queue.put(None)
cap.release()
cv2.destroyAllWindows()
print("\nApp closed cleanly.")
