"""
USAGE:
    python isl_recognition.py
    The script auto-downloads the MediaPipe hand model (~3 MB) on first run.
    Press 'q' to quit.

COMPATIBILITY:
    Works with mediapipe >= 0.10  (Tasks API — no mp.solutions needed)
"""

# ── Standard & Third-Party Imports ───────────────────────────────────────────
import cv2
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import math
import os
import urllib.request
from collections import deque

# New MediaPipe Tasks API (works for mediapipe 0.10+)
import mediapipe as mp
from mediapipe.tasks.python             import BaseOptions
from mediapipe.tasks.python.vision      import HandLandmarker, HandLandmarkerOptions, RunningMode
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarkerResult


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 ▸  MediaPipe Model Download & Initialisation
# ═══════════════════════════════════════════════════════════════════════════════

MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "hand_landmarker.task")


def ensure_model() -> str:
    """
    Download the MediaPipe hand-landmarker model file if not already present.
    Returns the local file path.
    """
    if not os.path.exists(MODEL_PATH):
        print(f"[INFO] Downloading hand landmarker model (~3 MB) ...")
        print(f"       From : {MODEL_URL}")
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print(f"[INFO] Model saved -> {MODEL_PATH}")
        except Exception as e:
            raise RuntimeError(
                f"\n[ERROR] Could not auto-download model: {e}\n"
                "Please download it manually:\n"
                f"  {MODEL_URL}\n"
                f"Place the file next to this script as:  hand_landmarker.task"
            ) from e
    return MODEL_PATH


def create_hand_detector(model_path: str):
    """
    Create a MediaPipe HandLandmarker in VIDEO mode (smooth per-frame tracking).
    """
    options = HandLandmarkerOptions(
        base_options                  = BaseOptions(model_asset_path=model_path),
        running_mode                  = RunningMode.VIDEO,
        num_hands                     = 1,
        # Slightly relaxed thresholds improve recall in non-ideal conditions.
        min_hand_detection_confidence = 0.45,
        min_hand_presence_confidence  = 0.4,
        min_tracking_confidence       = 0.35,
    )
    return HandLandmarker.create_from_options(options)


# ─── Connection pairs for drawing hand skeleton (no mp.solutions needed) ──────
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),        # thumb
    (0,5),(5,6),(6,7),(7,8),        # index
    (9,10),(10,11),(11,12),         # middle
    (13,14),(14,15),(15,16),        # ring
    (0,17),(17,18),(18,19),(19,20), # pinky
    (5,9),(9,13),(13,17),           # palm
]


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 ▸  Feature Extraction
# ═══════════════════════════════════════════════════════════════════════════════

FINGER_TIPS = [4, 8, 12, 16, 20]   # MediaPipe landmark indices for fingertips


def count_raised_fingers(landmarks) -> int:
    """
    Count raised fingers using finger-joint geometry.

    The previous coordinate-threshold approach is sensitive to camera tilt,
    hand orientation, and small landmark jitter. This version uses angles and
    relative distances, which are more robust in real-time webcam conditions.

    Returns int in [0, 5]
    """
    def dist(a: int, b: int) -> float:
        dx = landmarks[a].x - landmarks[b].x
        dy = landmarks[a].y - landmarks[b].y
        return math.hypot(dx, dy)

    def angle(a: int, b: int, c: int) -> float:
        # Angle at point b formed by segments ba and bc
        bax = landmarks[a].x - landmarks[b].x
        bay = landmarks[a].y - landmarks[b].y
        bcx = landmarks[c].x - landmarks[b].x
        bcy = landmarks[c].y - landmarks[b].y

        denom = (math.hypot(bax, bay) * math.hypot(bcx, bcy)) + 1e-8
        cos_val = (bax * bcx + bay * bcy) / denom
        cos_val = float(np.clip(cos_val, -1.0, 1.0))
        return math.degrees(math.acos(cos_val))

    count = 0

    # Thumb: combine joint-straightness and relative extension from wrist.
    thumb_joint_open = angle(2, 3, 4) > 142
    thumb_extended = dist(4, 0) > (dist(3, 0) * 1.04)
    thumb_separated = dist(4, 5) > dist(3, 5)
    if thumb_joint_open and thumb_extended and thumb_separated:
        count += 1

    # Other fingers: extended when PIP is straight and fingertip is farther
    # from the wrist than the PIP joint.
    for mcp, pip, tip in [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]:
        pip_angle = angle(mcp, pip, tip)
        is_straight = pip_angle > 148
        is_extended = dist(tip, 0) > (dist(pip, 0) * 1.02)
        if is_straight and is_extended:
            count += 1

    return int(np.clip(count, 0, 5))


def prepare_frame_for_detection(frame):
    """
    Improve low/uneven lighting robustness before MediaPipe inference.
    Applies CLAHE on luminance and returns an RGB frame for detector input.
    """
    # Fast brightness normalization: much cheaper than CLAHE per frame.
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y = cv2.equalizeHist(y)
    enhanced_bgr = cv2.cvtColor(cv2.merge((y, cr, cb)), cv2.COLOR_YCrCb2BGR)
    return cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)


def compute_hand_spread(landmarks, img_w: int, img_h: int) -> float:
    """
    Normalised average distance from each fingertip to the palm centre
    (landmark 9 = middle-finger MCP). Returns float approx in [0, 1].
    """
    cx = landmarks[9].x * img_w
    cy = landmarks[9].y * img_h
    diag = math.hypot(img_w, img_h)

    avg = sum(
        math.hypot(landmarks[t].x * img_w - cx,
                   landmarks[t].y * img_h - cy)
        for t in FINGER_TIPS
    ) / len(FINGER_TIPS)

    return avg / diag


def compute_hand_orientation(landmarks) -> float:
    """
    Approximate hand orientation in degrees [0, 180] using the
    wrist->middle-MCP vector.
    """
    dx =  landmarks[9].x - landmarks[0].x
    dy = -(landmarks[9].y - landmarks[0].y)   # flip y: image y is inverted
    return math.degrees(math.atan2(dy, dx)) % 180


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 ▸  Mamdani Fuzzy Inference System (scikit-fuzzy)
# ═══════════════════════════════════════════════════════════════════════════════

def build_fuzzy_system():
    """
    Build a Mamdani FIS with:
      Inputs  : finger_count [0-5],  hand_spread [0-1]
      Output  : gesture [0-5]  (1=ONE ... 5=FIVE)
      MFs     : all triangular (trimf)
      Rules   : 9 IF-THEN rules
    Returns a ready-to-use ControlSystemSimulation.
    """

    # Universe of discourse
    finger_count = ctrl.Antecedent(np.arange(0, 6,    0.1),  'finger_count')
    hand_spread  = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'hand_spread')
    gesture      = ctrl.Consequent(np.arange(0, 5.1,  0.1),  'gesture')

    # MFs - finger_count
    finger_count['zero']  = fuzz.trimf(finger_count.universe, [0, 0, 1])
    finger_count['one']   = fuzz.trimf(finger_count.universe, [0, 1, 2])
    finger_count['two']   = fuzz.trimf(finger_count.universe, [1, 2, 3])
    finger_count['three'] = fuzz.trimf(finger_count.universe, [2, 3, 4])
    finger_count['four']  = fuzz.trimf(finger_count.universe, [3, 4, 5])
    finger_count['five']  = fuzz.trimf(finger_count.universe, [4, 5, 5])

    # MFs - hand_spread
    hand_spread['closed'] = fuzz.trimf(hand_spread.universe, [0.00, 0.00, 0.25])
    hand_spread['medium'] = fuzz.trimf(hand_spread.universe, [0.15, 0.30, 0.50])
    hand_spread['open']   = fuzz.trimf(hand_spread.universe, [0.35, 0.65, 1.00])

    # MFs - gesture output  (centre = gesture number 1-5)
    gesture['one']   = fuzz.trimf(gesture.universe, [0.5, 1.0, 1.5])
    gesture['two']   = fuzz.trimf(gesture.universe, [1.5, 2.0, 2.5])
    gesture['three'] = fuzz.trimf(gesture.universe, [2.5, 3.0, 3.5])
    gesture['four']  = fuzz.trimf(gesture.universe, [3.5, 4.0, 4.5])
    gesture['five']  = fuzz.trimf(gesture.universe, [4.0, 5.0, 5.0])

    # Fuzzy rules
    rule1 = ctrl.Rule(finger_count['one']   & hand_spread['closed'], gesture['one'])
    rule2 = ctrl.Rule(finger_count['two']   & hand_spread['medium'], gesture['two'])
    rule3 = ctrl.Rule(finger_count['three'] & hand_spread['medium'], gesture['three'])
    rule4 = ctrl.Rule(finger_count['four']  & hand_spread['medium'], gesture['four'])
    rule5 = ctrl.Rule(finger_count['five']  & hand_spread['open'],   gesture['five'])
    # Relaxed rules to handle slight spread variation
    rule6 = ctrl.Rule(finger_count['one']   & hand_spread['medium'], gesture['one'])
    rule7 = ctrl.Rule(finger_count['two']   & hand_spread['open'],   gesture['two'])
    rule8 = ctrl.Rule(finger_count['four']  & hand_spread['open'],   gesture['four'])
    rule9 = ctrl.Rule(finger_count['five']  & hand_spread['medium'], gesture['five'])
    # Extra tolerance rules so prediction is less sensitive to spread/orientation.
    rule10 = ctrl.Rule(finger_count['three'] & hand_spread['open'],   gesture['three'])
    rule11 = ctrl.Rule(finger_count['three'] & hand_spread['closed'], gesture['three'])
    rule12 = ctrl.Rule(finger_count['four']  & hand_spread['closed'], gesture['four'])
    rule13 = ctrl.Rule(finger_count['two']   & hand_spread['closed'], gesture['two'])
    rule14 = ctrl.Rule(finger_count['five']  & hand_spread['closed'], gesture['five'])

    system = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5,
                                 rule6, rule7, rule8, rule9,
                                 rule10, rule11, rule12, rule13, rule14])
    return ctrl.ControlSystemSimulation(system)


_CENTRES = {1.0: "ONE", 2.0: "TWO", 3.0: "THREE", 4.0: "FOUR", 5.0: "FIVE"}


def run_fuzzy_inference(sim, finger_count_val: float, spread_val: float) -> str:
    """
    Run the FIS and map the defuzzified output to a gesture label.
    Returns 'UNKNOWN' if no rule fires or output is too ambiguous.
    """
    try:
        sim.input['finger_count'] = float(np.clip(finger_count_val, 0, 5))
        sim.input['hand_spread']  = float(np.clip(spread_val,       0, 1))
        sim.compute()
        crisp = sim.output['gesture']
    except Exception:
        return "UNKNOWN"

    nearest = min(_CENTRES, key=lambda c: abs(c - crisp))
    if abs(nearest - crisp) <= 0.8:
        return _CENTRES[nearest]

    # Fallback for responsiveness when output is marginal but finger count is clear.
    rounded_count = int(round(float(np.clip(finger_count_val, 0, 5))))
    return _CENTRES.get(float(rounded_count), "UNKNOWN")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 ▸  Display Utilities
# ═══════════════════════════════════════════════════════════════════════════════

COLOURS = {
    "ONE":     (0,   255, 100),
    "TWO":     (0,   200, 255),
    "THREE":   (255, 165,   0),
    "FOUR":    (255,  60, 120),
    "FIVE":    (80,  255, 255),
    "UNKNOWN": (130, 130, 130),
}


def draw_landmarks_manual(frame, landmarks, img_w: int, img_h: int,
                           colour=(0, 220, 90)):
    """Draw hand skeleton manually (no mp.solutions dependency)."""
    pts = [(int(lm.x * img_w), int(lm.y * img_h)) for lm in landmarks]
    for (a, b) in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], colour, 2, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(frame, pt, 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, pt, 4, colour,           1, cv2.LINE_AA)


def draw_overlay(frame, gesture_label: str, finger_count: int,
                 spread: float, orientation: float):
    """Render prediction label and debug info on the frame."""
    h, w   = frame.shape[:2]
    colour = COLOURS.get(gesture_label, COLOURS["UNKNOWN"])

    # Dark translucent banner
    banner = frame.copy()
    cv2.rectangle(banner, (0, 0), (w, 90), (10, 10, 20), -1)
    cv2.addWeighted(banner, 0.6, frame, 0.4, 0, frame)

    # Large gesture label
    cv2.putText(frame, f"ISL : {gesture_label}",
                (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.6, colour, 3, cv2.LINE_AA)

    # Debug metrics
    for i, txt in enumerate([f"Fingers : {finger_count}",
                              f"Spread  : {spread:.3f}",
                              f"Orient  : {orientation:.1f} deg"]):
        cv2.putText(frame, txt, (15, h - 85 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.rectangle(frame, (2, 2), (w - 2, h - 2), colour, 2)
    return frame


def fit_frame_to_window(frame, target_w: int, target_h: int):
    """Resize frame to fit window while preserving aspect ratio (letterbox)."""
    if target_w <= 0 or target_h <= 0:
        return frame

    src_h, src_w = frame.shape[:2]
    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, int(src_w * scale))
    new_h = max(1, int(src_h * scale))

    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x_off = (target_w - new_w) // 2
    y_off = (target_h - new_h) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 ▸  Main Loop
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Fuzzy Logic ISL Recognition -- Soft Computing Assignment")
    print("=" * 60)
    print("  Recognises: ONE  TWO  THREE  FOUR  FIVE")
    print("  Press  'q'  to quit.")
    print("=" * 60)

    model_path = ensure_model()

    print("[INFO] Building Mamdani Fuzzy Inference System ...")
    fuzzy_sim = build_fuzzy_system()
    print("[INFO] FIS ready.\n")

    detector = create_hand_detector(model_path)

    window_name = "Fuzzy ISL Recognition"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1000, 750)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        detector.close()
        return

    # Slightly lower resolution improves throughput on modest hardware.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  480)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

    gesture_label = "UNKNOWN"
    finger_count  = 0
    spread        = 0.0
    orientation   = 0.0
    frame_idx     = 0
    # Keep smoothing light to avoid perception of delayed classification.
    finger_hist   = deque(maxlen=3)
    spread_hist   = deque(maxlen=3)

    print("[INFO] Webcam open -- show your hand to the camera.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame    = cv2.flip(frame, 1)              # mirror effect
        h, w     = frame.shape[:2]
        frame_idx += 1

        # Use lighting-normalised RGB for better detection stability.
        rgb_for_detection = prepare_frame_for_detection(frame)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_for_detection)

        # Timestamp in ms (VIDEO mode requires monotonically increasing timestamps)
        ts_ms  = int(cap.get(cv2.CAP_PROP_POS_MSEC)) or (frame_idx * 33)
        result = detector.detect_for_video(mp_img, ts_ms)

        if result.hand_landmarks:
            lm = result.hand_landmarks[0]          # first detected hand

            draw_landmarks_manual(frame, lm, w, h)

            # Feature extraction
            raw_count    = count_raised_fingers(lm)
            raw_spread   = compute_hand_spread(lm, w, h)
            orientation  = compute_hand_orientation(lm)

            # Short-window temporal smoothing to reduce 3/4/5 flicker.
            finger_hist.append(raw_count)
            spread_hist.append(raw_spread)
            finger_count = int(round(float(np.median(finger_hist))))
            spread       = float(np.median(spread_hist))

            # Fuzzy inference
            gesture_label = run_fuzzy_inference(fuzzy_sim, finger_count, spread)
        else:
            finger_count  = 0
            spread        = 0.0
            orientation   = 0.0
            gesture_label = "UNKNOWN"
            finger_hist.clear()
            spread_hist.clear()

        frame = draw_overlay(frame, gesture_label, finger_count, spread, orientation)

        try:
            _, _, win_w, win_h = cv2.getWindowImageRect(window_name)
            display_frame = fit_frame_to_window(frame, win_w, win_h)
        except Exception:
            display_frame = frame

        cv2.imshow(window_name, display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("[INFO] Session ended.")


if __name__ == "__main__":
    main()