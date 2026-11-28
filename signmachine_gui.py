from message_gui import MessageGUI
from camera_gui import CameraGUI
from PyQt6.QtWidgets import QApplication
import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
import textwrap
import csv
import os
from datetime import datetime

# psutil is optional. If unavailable, CPU/RAM will be shown as N/A.
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    psutil = None
    PSUTIL_AVAILABLE = False

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "./hand_gesture_model_main_DrHeHoIcTh.pkl"

# Capture resolution (camera picks the closest supported mode).
# Lower these if the Pi is too slow.
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

# Size of the window shown on screen
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480

MAX_CAMERA_INDEX = 10

# Gesture append logic (UNCHANGED)
HOLD_TIME = 0.35          # seconds a gesture must be held before it is added
LOST_GRACE_TIME = 0.25    # seconds of lost/uncertain detection tolerated before reset
THRESHOLD = 0.8           # minimum model confidence

# ==========================================
# BENCHMARK CONFIGURATION
# ==========================================

ENABLE_BENCHMARK = True
SAVE_CSV_LOG = True
SHOW_BENCHMARK_OVERLAY = True
PRINT_SUMMARY_EVERY = 5.0       # seconds
RESOURCE_SAMPLE_INTERVAL = 1.0 # seconds; resource sampling is not done every frame

# CSV is saved in the current working directory.
CSV_PREFIX = "signmachine_benchmark"

# Message
message_words = []

# ==========================================
# LOAD ML MODEL
# ==========================================

print("\n[INFO] Loading ML model...")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

print("[INFO] Model loaded successfully!")

EXPECTED_FEATURES = getattr(model, "n_features_in_", 42)

if EXPECTED_FEATURES != 42:
    raise ValueError(f"Expected 42 features, got {EXPECTED_FEATURES}")

if not hasattr(model, "predict_proba"):
    raise ValueError("Model has no predict_proba(); cannot apply confidence threshold.")

# Class names come straight from the model (no manual label mapping)
MODEL_CLASSES = [str(c) for c in model.classes_]
print(f"[INFO] Model classes: {MODEL_CLASSES}")

# ==========================================
# BENCHMARK HELPERS
# ==========================================

def read_cpu_temperature():
    """Read Raspberry Pi CPU temperature. Returns Celsius or None."""
    thermal_paths = [
        "/sys/class/thermal/thermal_zone0/temp",
        "/sys/devices/virtual/thermal/thermal_zone0/temp"
    ]

    for path in thermal_paths:
        try:
            with open(path, "r") as f:
                value = float(f.read().strip())
            # Linux thermal zone normally reports millidegrees Celsius.
            return value / 1000.0 if value > 1000 else value
        except (OSError, ValueError):
            continue

    return None


def percentile(values, q):
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float32), q))


def safe_mean(values):
    return float(np.mean(values)) if values else 0.0


def create_benchmark_csv():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"{CSV_PREFIX}_{timestamp}.csv"
    file = open(path, "w", newline="", encoding="utf-8")
    writer = csv.writer(file)
    writer.writerow([
        "timestamp", "frame_number", "gesture", "confidence",
        "camera_read_ms", "mediapipe_ms", "landmark_extract_ms",
        "model_predict_ms", "recognition_append_delay_ms",
        "pipeline_ms", "camera_to_display_submit_ms", "loop_fps",
        "cpu_process_percent", "ram_process_mb", "cpu_temperature_c"
    ])
    file.flush()
    return file, writer, path


def print_benchmark_summary(frame_count, elapsed_seconds, fps_values,
                            read_values, mediapipe_values, extract_values,
                            predict_values, pipeline_values, processing_values,
                            display_path_values, append_delays,
                            cpu_values, ram_values, temp_values):
    print("\n========== SIGN MACHINE BENCHMARK ==========")
    print(f"Runtime:                 {elapsed_seconds:.1f} s")
    print(f"Frames processed:        {frame_count}")
    print(f"Average FPS:             {safe_mean(fps_values):.2f}")
    print(f"Camera read avg:         {safe_mean(read_values):.2f} ms")
    print(f"MediaPipe avg:           {safe_mean(mediapipe_values):.2f} ms")
    print(f"Landmark extraction avg: {safe_mean(extract_values):.2f} ms")
    print(f"Random Forest avg:       {safe_mean(predict_values):.2f} ms")
    print(f"Pipeline latency avg:    {safe_mean(pipeline_values):.2f} ms")
    print(f"Pipeline latency p95:    {percentile(pipeline_values, 95):.2f} ms")
    print(f"Frame latency avg:       {safe_mean(processing_values):.2f} ms")
    print(f"Frame latency p95:       {percentile(processing_values, 95):.2f} ms")
    print(f"Camera-to-display avg:   {safe_mean(display_path_values):.2f} ms")
    print(f"Camera-to-display p95:   {percentile(display_path_values, 95):.2f} ms")

    if append_delays:
        print(f"Recognition delay avg:   {safe_mean(append_delays):.2f} ms")
        print(f"Recognition delay p95:   {percentile(append_delays, 95):.2f} ms")
    else:
        print("Recognition delay:       No gesture was appended yet")

    if cpu_values:
        print(f"Process CPU avg:          {safe_mean(cpu_values):.1f}%")
    else:
        print("Process CPU avg:          N/A (install psutil)")

    if ram_values:
        print(f"Process RAM avg:          {safe_mean(ram_values):.1f} MB")
    else:
        print("Process RAM avg:          N/A (install psutil)")

    if temp_values:
        print(f"CPU temperature avg/max:  {safe_mean(temp_values):.1f} / {max(temp_values):.1f} C")
    else:
        print("CPU temperature:          N/A")
    print("============================================\n")


# ==========================================
# CAMERA DETECTION
# ==========================================

def open_camera(index):

    # Raspberry Pi Linux: try V4L2 first
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)

    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        return cap

    cap.release()
    return None


def detect_cameras():

    print("\n[INFO] Scanning available cameras...")

    available_cameras = []

    for index in range(MAX_CAMERA_INDEX):

        cap = open_camera(index)

        if cap is not None:

            success, frame = cap.read()

            if success and frame is not None:
                available_cameras.append(index)
                print(f"[FOUND] Camera index: {index}")

            cap.release()

    return available_cameras


def select_camera():

    available = detect_cameras()

    if not available:
        raise RuntimeError("No available cameras found!")

    print("\n========== CAMERA SELECTION ==========")

    for index in available:
        print(f"  [{index}] Camera {index}")

    print("======================================")

    while True:

        try:
            selected = available[0]

            if selected in available:
                print(f"\n[INFO] Selected camera: {selected}")
                return selected

            print("[ERROR] Invalid camera index!")

        except ValueError:
            print("[ERROR] Please enter a number!")


# ==========================================
# INITIALIZE MEDIAPIPE
# ==========================================

from mediapipe_compat import mp_hands, mp_drawing

# model_complexity=1 matches hand_gesture_app.py. Set to 0 if FPS is too low.
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# ==========================================
# LANDMARK EXTRACTION
# ==========================================

def extract_landmarks(hand_landmarks):
    """
    Each landmark is expressed relative to the hand's min x / min y
    (same as hand_gesture_app.py), so features don't depend on where
    the hand is in the frame.
    """

    xs = [p.x for p in hand_landmarks.landmark]
    ys = [p.y for p in hand_landmarks.landmark]

    min_x = min(xs)
    min_y = min(ys)

    features = []

    for p in hand_landmarks.landmark:
        features.extend([
            p.x - min_x,
            p.y - min_y
        ])

    return np.array(features, dtype=np.float32).reshape(1, -1)


def predict_gesture(X):
    """Return (label, confidence); label is None if below the threshold."""

    probabilities = model.predict_proba(X)[0]

    best_index = int(np.argmax(probabilities))
    confidence = float(probabilities[best_index])

    if confidence <= THRESHOLD:
        return None, confidence

    return MODEL_CLASSES[best_index], confidence


# ==========================================
# MESSAGE MANAGEMENT
# ==========================================

def update_message(prediction):

    message_words.append(prediction)

    print(f"[MESSAGE] {' '.join(message_words)}")


def delete_last_word():

    if message_words:
        deleted = message_words.pop()
        print(f"[MESSAGE] Deleted: {deleted}")

    else:
        print("[MESSAGE] Nothing to delete!")


def get_message():

    return " ".join(message_words)


# ==========================================
# MESSAGE RENDERING
# ==========================================

def wrap_message(message, max_chars):

    if not message:
        return ["Waiting for gesture..."]

    return textwrap.wrap(
        message,
        width=max_chars,
        break_long_words=True,
        break_on_hyphens=False
    )


def draw_message_window(message):

    window = np.zeros((300, 900, 3), dtype=np.uint8)

    cv2.putText(
        window,
        "SIGN MACHINE - MESSAGE",
        (25, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 200, 255),
        2
    )

    lines = wrap_message(message, 48)

    y = 95

    for line in lines:

        if y > 260:
            break

        cv2.putText(
            window,
            line,
            (25, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2
        )

        y += 40

    cv2.putText(
        window,
        "P: Delete last word     Q: Quit",
        (25, 285),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 180, 180),
        1
    )

    return window


def draw_camera_message(frame, message):

    height, width, _ = frame.shape

    panel_height = 105

    # Dark panel at the bottom
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, height - panel_height),
        (width, height),
        (20, 20, 20),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.85,
        frame,
        0.15,
        0,
        frame
    )

    cv2.putText(
        frame,
        "MESSAGE:",
        (10, height - 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 200, 255),
        2
    )

    lines = wrap_message(message, 65)

    y = height - 43

    # Display latest lines
    for line in lines[-2:]:

        cv2.putText(
            frame,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

        y += 25


# ==========================================
# MAIN APPLICATION
# ==========================================

cap = None
benchmark_file = None

try:

    # Camera selection BEFORE opening main camera
    camera_index = select_camera()

    cap = open_camera(camera_index)

    if cap is None:
        raise RuntimeError("Cannot open selected camera!")

    actual_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    print("\n[INFO] Camera started!")
    print(f"[INFO] Camera resolution: {actual_w:.0f}x{actual_h:.0f}")
    print("[INFO] Press P to delete last word.")
    print("[INFO] Press Q to quit.")
    print("[INFO] Press B to show/hide benchmark overlay.")

    # Create two windows
    app = QApplication.instance() or QApplication([])
    camera_gui = CameraGUI()
    camera_gui.showFullScreen()

    message_gui = MessageGUI()
    message_gui.show_on_waveshare()

    # ======================================
    # APPEND STATE
    # ======================================

    candidate_label = None
    candidate_start_time = 0

    committed_label = None

    last_valid_time = 0

    # ======================================
    # BENCHMARK STATE
    # ======================================

    show_benchmark = SHOW_BENCHMARK_OVERLAY
    frame_count = 0
    session_start = time.perf_counter()
    previous_time = session_start
    last_summary_time = session_start
    last_resource_sample = 0.0

    fps_values = []
    read_values = []
    mediapipe_values = []
    extract_values = []
    predict_values = []
    pipeline_values = []
    processing_values = []
    display_path_values = []
    append_delays = []
    cpu_values = []
    ram_values = []
    temp_values = []

    process = psutil.Process(os.getpid()) if PSUTIL_AVAILABLE else None
    if process is not None:
        process.cpu_percent(interval=None)  # prime non-blocking CPU measurement

    csv_writer = None
    csv_path = None
    if ENABLE_BENCHMARK and SAVE_CSV_LOG:
        benchmark_file, csv_writer, csv_path = create_benchmark_csv()
        print(f"[BENCHMARK] CSV log: {os.path.abspath(csv_path)}")

    latest_cpu = None
    latest_ram = None
    latest_temp = None
    latest_read_ms = 0.0
    latest_mp_ms = 0.0
    latest_extract_ms = 0.0
    latest_predict_ms = 0.0
    latest_pipeline_ms = 0.0
    latest_processing_ms = 0.0
    latest_append_delay_ms = None
    last_append_delay_ms = None
    latest_hold_elapsed_ms = 0.0

    # ======================================
    # MAIN LOOP
    # ======================================

    while cap.isOpened():

        frame_start = time.perf_counter()

        # Camera read timing
        stage_start = time.perf_counter()
        success, frame = cap.read()
        latest_read_ms = (time.perf_counter() - stage_start) * 1000.0

        if not success:
            print("[WARNING] Cannot read camera frame!")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # MediaPipe timing
        stage_start = time.perf_counter()
        results = hands.process(rgb_frame)
        latest_mp_ms = (time.perf_counter() - stage_start) * 1000.0

        prediction_text = "No hand detected"

        current_prediction = None
        confidence = 0.0
        latest_extract_ms = 0.0
        latest_predict_ms = 0.0

        # ==================================
        # HAND DETECTION
        # ==================================

        if results.multi_hand_landmarks:

            hand_landmarks = results.multi_hand_landmarks[0]

            # Landmark normalization / extraction timing
            stage_start = time.perf_counter()
            X = extract_landmarks(hand_landmarks)
            latest_extract_ms = (time.perf_counter() - stage_start) * 1000.0

            # ML prediction timing
            stage_start = time.perf_counter()
            current_prediction, confidence = predict_gesture(X)
            latest_predict_ms = (time.perf_counter() - stage_start) * 1000.0

            if current_prediction is not None:
                prediction_text = f"{current_prediction} ({confidence:.0%})"
            else:
                prediction_text = f"None ({confidence:.0%})"

            # Draw landmarks
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

        # ==================================
        # GESTURE APPEND LOGIC (UNCHANGED)
        # ==================================

        current_time = time.perf_counter()
        latest_append_delay_ms = None
        latest_hold_elapsed_ms = 0.0

        if current_prediction is not None:

            last_valid_time = current_time

            if current_prediction != candidate_label:

                candidate_label = current_prediction
                candidate_start_time = current_time

            elapsed = current_time - candidate_start_time
            latest_hold_elapsed_ms = elapsed * 1000.0

            if (
                elapsed >= HOLD_TIME
                and current_prediction != committed_label
            ):

                # Actual delay from first candidate prediction until append.
                latest_append_delay_ms = elapsed * 1000.0
                last_append_delay_ms = latest_append_delay_ms
                append_delays.append(latest_append_delay_ms)

                update_message(current_prediction)

                committed_label = current_prediction

        else:

            # Only reset after the gesture has been lost for a while,
            # so one bad frame does not cause duplicate words.
            if current_time - last_valid_time > LOST_GRACE_TIME:
                candidate_label = None
                candidate_start_time = 0
                committed_label = None

        # ==================================
        # FPS AND FRAME TIMING
        # ==================================

        loop_fps = 1.0 / max(
            current_time - previous_time,
            0.000001
        )
        previous_time = current_time

        latest_pipeline_ms = (
            latest_mp_ms + latest_extract_ms + latest_predict_ms
        )

        # From start of cap.read() to completed inference/append logic.
        latest_processing_ms = (time.perf_counter() - frame_start) * 1000.0

        frame_count += 1
        if ENABLE_BENCHMARK:
            fps_values.append(loop_fps)
            read_values.append(latest_read_ms)
            mediapipe_values.append(latest_mp_ms)
            extract_values.append(latest_extract_ms)
            predict_values.append(latest_predict_ms)
            pipeline_values.append(latest_pipeline_ms)
            processing_values.append(latest_processing_ms)

        # ==================================
        # RESOURCE MONITORING
        # ==================================

        elapsed_session = time.perf_counter() - session_start
        if ENABLE_BENCHMARK and elapsed_session - last_resource_sample >= RESOURCE_SAMPLE_INTERVAL:
            last_resource_sample = elapsed_session

            if process is not None:
                try:
                    latest_cpu = process.cpu_percent(interval=None)
                    latest_ram = process.memory_info().rss / (1024 * 1024)
                    cpu_values.append(latest_cpu)
                    ram_values.append(latest_ram)
                except (psutil.Error, OSError):
                    latest_cpu = None
                    latest_ram = None

            latest_temp = read_cpu_temperature()
            if latest_temp is not None:
                temp_values.append(latest_temp)

        # ==================================
        # CAMERA WINDOW
        # ==================================

        # SIGN MACHINE DASHBOARD
        message = get_message()
        message = get_message()

        camera_gui.update_message(message)
        camera_gui.update_view(
            frame, prediction_text,
            latest_pipeline_ms,
            latest_processing_ms,
            loop_fps,
            latest_read_ms,
            latest_mp_ms,
            latest_extract_ms,
            latest_predict_ms,
            last_append_delay_ms,
            show_benchmark
        )

        app.processEvents()

        message_frame = draw_message_window(message)


        message_gui.update_message(message)
        app.processEvents()

        # End-to-end display-path timing is sampled up to imshow submission.
        display_path_ms = (time.perf_counter() - frame_start) * 1000.0
        if ENABLE_BENCHMARK:
            display_path_values.append(display_path_ms)

        # ==================================
        # CSV LOGGING
        # ==================================

        if csv_writer is not None:
            csv_writer.writerow([
                datetime.now().isoformat(timespec="milliseconds"),
                frame_count,
                current_prediction or "",
                f"{confidence:.5f}",
                f"{latest_read_ms:.4f}",
                f"{latest_mp_ms:.4f}",
                f"{latest_extract_ms:.4f}",
                f"{latest_predict_ms:.4f}",
                f"{latest_append_delay_ms:.4f}" if latest_append_delay_ms is not None else "",
                f"{latest_pipeline_ms:.4f}",
                f"{display_path_ms:.4f}",
                f"{loop_fps:.4f}",
                f"{latest_cpu:.2f}" if latest_cpu is not None else "",
                f"{latest_ram:.2f}" if latest_ram is not None else "",
                f"{latest_temp:.2f}" if latest_temp is not None else ""
            ])

            # Flush periodically rather than every frame to reduce I/O overhead.
            if frame_count % 30 == 0:
                benchmark_file.flush()

        # ==================================
        # PERIODIC SUMMARY
        # ==================================

        now_perf = time.perf_counter()
        if ENABLE_BENCHMARK and now_perf - last_summary_time >= PRINT_SUMMARY_EVERY:
            print(
                f"[BENCHMARK] FPS={safe_mean(fps_values[-100:]):.1f} | "
                f"MP={latest_mp_ms:.1f}ms | RF={latest_predict_ms:.2f}ms | "
                f"Frame={latest_processing_ms:.1f}ms | "
                f"CPU={latest_cpu if latest_cpu is not None else 'N/A'} | "
                f"RAM={latest_ram if latest_ram is not None else 'N/A'}MB | "
                f"Temp={latest_temp if latest_temp is not None else 'N/A'}C"
            )
            last_summary_time = now_perf

        # ==================================
        # KEYBOARD CONTROLS
        # ==================================

        app.processEvents()
        key = -1
        gui_key = camera_gui.take_key()
        if gui_key != -1:
            key = gui_key

        if key in (ord("q"), ord("Q")):
            break

        elif key in (ord("p"), ord("P")):
            delete_last_word()

        elif key in (ord("b"), ord("B")):
            show_benchmark = not show_benchmark
            print(f"[BENCHMARK] Overlay: {'ON' if show_benchmark else 'OFF'}")

finally:

    # ======================================
    # CLEANUP
    # ======================================

    if cap is not None:
        cap.release()

    hands.close()

    cv2.destroyAllWindows()

    if benchmark_file is not None:
        benchmark_file.flush()
        benchmark_file.close()

    # Final report
    if ENABLE_BENCHMARK and 'session_start' in locals():
        total_runtime = time.perf_counter() - session_start
        print_benchmark_summary(
            frame_count,
            total_runtime,
            fps_values,
            read_values,
            mediapipe_values,
            extract_values,
            predict_values,
            pipeline_values,
            processing_values,
            display_path_values,
            append_delays,
            cpu_values,
            ram_values,
            temp_values
        )

        if csv_path:
            print(f"[BENCHMARK] Full frame-by-frame log saved to: {os.path.abspath(csv_path)}")

    print("\n[INFO] Application closed.")
