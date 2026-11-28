import cv2
import time
import numpy as np
import mediapipe as mp
from pathlib import Path
from types import SimpleNamespace
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

class Hands:
    def __init__(self, **kwargs):
        model_path = Path(__file__).parent / "hand_landmarker.task"

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=kwargs.get("max_num_hands", 1),
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.detector = vision.HandLandmarker.create_from_options(options)
        self.last_timestamp = -1

    def process(self, rgb_frame):
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_frame)
        )

        timestamp = max(
            time.monotonic_ns() // 1000000,
            self.last_timestamp + 1
        )
        self.last_timestamp = timestamp

        result = self.detector.detect_for_video(
            image, timestamp
        )

        landmarks = [
            SimpleNamespace(landmark=hand)
            for hand in result.hand_landmarks
        ]

        return SimpleNamespace(
            multi_hand_landmarks=landmarks
        )

    def close(self):
        self.detector.close()


def draw_landmarks(frame, hand_landmarks,
                   connections=None, *args, **kwargs):

    height, width = frame.shape[:2]

    points = [
        (int(p.x * width), int(p.y * height))
        for p in hand_landmarks.landmark
    ]

    for a, b in connections or HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b],
                 (0, 255, 0), 2)

    for point in points:
        cv2.circle(frame, point, 4,
                   (0, 0, 255), -1)


mp_hands = SimpleNamespace(
    Hands=Hands,
    HAND_CONNECTIONS=HAND_CONNECTIONS
)

mp_drawing = SimpleNamespace(
    draw_landmarks=draw_landmarks
)
