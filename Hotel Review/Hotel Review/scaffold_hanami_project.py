from pathlib import Path
import textwrap


ROOT = Path(r"D:\Portfolio Project\Computer vision\Hanami")


def write_file(relative_path: str, content: str) -> None:
    path = ROOT / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).lstrip(), encoding="utf-8")


FILES = {
    "requirements.txt": r"""
        # Hanami - hand-gesture-controlled 3D spatial sandbox
        # Only the dependencies requested in the brief are listed here.
        numpy==1.26.4
        opencv-python==4.10.0.84
        mediapipe==0.10.14
        ursina==7.0.0
    """,
    ".gitignore": r"""
        .venv/
        __pycache__/
        *.pyc
        models/*.task
        *.log
    """,
    "README.md": r"""
        # Hanami

        Hanami is a desktop Python app for building block structures in a 3D scene using hand gestures. It uses OpenCV for webcam capture, MediaPipe Tasks `HandLandmarker` for hand landmarks, Ursina/Panda3D for rendering, and NumPy for math.

        ## What Is Implemented

        - Webcam capture and MediaPipe hand tracking on a background thread.
        - Thread-safe shared state between CV inference and the Ursina render loop.
        - Standalone OpenCV debug window with hand skeleton overlay.
        - Smoothed hand landmarks and derived gesture signals.
        - Pinch to spawn, drag, and drop grid-snapped blocks.
        - Fist hold near a block to delete it.
        - Two-hand spread to scale the structure.
        - Two-hand rotation to rotate the structure.
        - Pooled cherry blossom petal system with wind drift, recycling, block settling, and hand repulsion.
        - In-window picture-in-picture webcam overlay.
        - Minimal status UI, FPS display, block count, and gesture legend.

        ## Setup

        Open PowerShell in this folder:

        ```powershell
        cd "D:\Portfolio Project\Computer vision\Hanami"
        python -m venv .venv
        .\.venv\Scripts\activate
        python -m pip install --upgrade pip
        pip install -r requirements.txt
        ```

        Download the MediaPipe hand model:

        ```powershell
        python scripts\download_hand_model.py
        ```

        If automatic download fails, manually download `hand_landmarker.task` from Google's MediaPipe model storage and place it here:

        ```text
        D:\Portfolio Project\Computer vision\Hanami\models\hand_landmarker.task
        ```

        ## Run The Standalone Camera Debugger

        Run this first to confirm your webcam and hand tracking work:

        ```powershell
        python scripts\debug_hand_window.py
        ```

        Press `q` or `Esc` to close the debug window.

        ## Run The Full 3D App

        ```powershell
        python scripts\run_hanami.py
        ```

        ## Controls

        - Pinch thumb and index finger: spawn and hold a block.
        - Move while pinching: drag the active block.
        - Release pinch: drop and grid-snap the block.
        - Hold a fist near a block for about 0.5 seconds: delete that block.
        - Move two hands apart/together: scale the structure.
        - Rotate two hands around each other: rotate the structure.
        - Open palm and wave: scatter cherry blossom petals.
        - `P`: toggle webcam picture-in-picture panel.
        - `H`: show or hide the gesture legend.
        - `F`: toggle FPS/status panel.
        - `Esc` or `Q`: quit.

        ## Notes

        The app is tuned conservatively for integrated graphics: webcam resolution is 640x480, MediaPipe runs on CPU, and the petal count starts at 150. If performance is low, reduce `PETAL_COUNT` in `src/hanami/config.py`.
    """,
    "src/hanami/__init__.py": r'''
        """Hanami - hand-gesture-controlled 3D spatial sandbox."""

        __version__ = "0.1.0"
    ''',
    "src/hanami/config.py": r'''
        """Tunable constants for Hanami."""

        from pathlib import Path

        PROJECT_ROOT = Path(__file__).resolve().parents[2]
        MODEL_DIR = PROJECT_ROOT / "models"
        HAND_MODEL_PATH = MODEL_DIR / "hand_landmarker.task"
        HAND_MODEL_URL = (
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task"
        )

        CAMERA_INDEX = 0
        CAMERA_WIDTH = 640
        CAMERA_HEIGHT = 480
        MAX_HANDS = 2
        HAND_TRACK_FPS_CAP = 30

        OE_MIN_CUTOFF = 1.2
        OE_BETA = 0.015
        OE_DCUTOFF = 1.0

        PINCH_ON = 0.75
        PINCH_OFF = 0.55
        PINCH_STRENGTH_SCALE = 0.60
        FIST_THRESHOLD = 0.70
        OPEN_PALM_THRESHOLD = 1.05
        DELETE_HOLD_SECONDS = 0.50

        WORLD_X_RANGE = 7.0
        WORLD_Y_RANGE = 4.2
        WORLD_Z_NEAR = -1.0
        WORLD_Z_FAR = 4.5
        HAND_SIZE_NEAR = 0.32
        HAND_SIZE_FAR = 0.08
        GRID_SIZE = 0.5
        BLOCK_SIZE = 0.5

        PETAL_COUNT = 150
        PETAL_SIZE = 0.075
        PETAL_TOP_Y = 3.6
        PETAL_FLOOR_Y = -1.1
        PETAL_SPAN_X = 9.0
        PETAL_SPAN_Z_NEAR = -1.0
        PETAL_SPAN_Z_FAR = 5.0
        PETAL_DRIFT = 0.45
        PETAL_WIND = 0.24
        PETAL_REPULSE_RADIUS = 1.25
        PETAL_REPULSE = 1.6
        PETAL_SETTLE_PAD = 0.30
        HAND_SPEED_SCALE = 16.0

        PIP_WIDTH = 320
        PIP_HEIGHT = 240
    ''',
    "src/hanami/filters.py": r'''
        """Smoothing filters used by the hand-tracking pipeline."""

        from __future__ import annotations

        import math
        import time


        class LowPassFilter:
            def __init__(self) -> None:
                self.initialized = False
                self.previous = 0.0

            def apply(self, value: float, alpha: float) -> float:
                if not self.initialized:
                    self.initialized = True
                    self.previous = value
                    return value
                filtered = alpha * value + (1.0 - alpha) * self.previous
                self.previous = filtered
                return filtered


        class OneEuroFilter:
            """Small reusable One Euro Filter for jitter reduction."""

            def __init__(self, min_cutoff: float = 1.2, beta: float = 0.015, d_cutoff: float = 1.0) -> None:
                self.min_cutoff = min_cutoff
                self.beta = beta
                self.d_cutoff = d_cutoff
                self.x_filter = LowPassFilter()
                self.dx_filter = LowPassFilter()
                self.last_time = None

            @staticmethod
            def _alpha(cutoff: float, dt: float) -> float:
                tau = 1.0 / (2.0 * math.pi * cutoff)
                return 1.0 / (1.0 + tau / dt)

            def apply(self, value: float, timestamp: float | None = None) -> float:
                now = time.perf_counter() if timestamp is None else timestamp
                if self.last_time is None:
                    self.last_time = now
                    return self.x_filter.apply(value, 1.0)

                dt = max(now - self.last_time, 1e-4)
                self.last_time = now
                previous = self.x_filter.previous
                dx = (value - previous) / dt
                edx = self.dx_filter.apply(dx, self._alpha(self.d_cutoff, dt))
                cutoff = self.min_cutoff + self.beta * abs(edx)
                return self.x_filter.apply(value, self._alpha(cutoff, dt))
    ''',
    "src/hanami/shared_state.py": r'''
        """Thread-safe shared state shared by hand tracking and rendering."""

        from __future__ import annotations

        import threading
        from dataclasses import dataclass, field
        from typing import List, Tuple


        @dataclass
        class HandState:
            present: bool = False
            label: str = ""
            landmarks: List[Tuple[float, float, float]] = field(default_factory=list)
            hand_size: float = 0.0
            pinch_strength: float = 0.0
            is_fist: bool = False
            is_open_palm: bool = False
            position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
            velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)


        @dataclass
        class SharedState:
            hands: List[HandState] = field(default_factory=lambda: [HandState(), HandState()])
            detection_status: str = "lost"
            fps_hand_tracking: float = 0.0
            tracking_ready: bool = False
            lock: threading.Lock = field(default_factory=threading.Lock)

            def update(self, hands: List[HandState], detection_status: str, fps: float) -> None:
                with self.lock:
                    self.hands = hands[:2] + [HandState()] * max(0, 2 - len(hands))
                    self.detection_status = detection_status
                    self.fps_hand_tracking = fps

            def set_ready(self, ready: bool) -> None:
                with self.lock:
                    self.tracking_ready = ready

            def snapshot(self) -> dict:
                with self.lock:
                    return {
                        "hands": [
                            {
                                "present": h.present,
                                "label": h.label,
                                "landmarks": list(h.landmarks),
                                "hand_size": h.hand_size,
                                "pinch_strength": h.pinch_strength,
                                "is_fist": h.is_fist,
                                "is_open_palm": h.is_open_palm,
                                "position": tuple(h.position),
                                "velocity": tuple(h.velocity),
                            }
                            for h in self.hands
                        ],
                        "detection_status": self.detection_status,
                        "fps_hand_tracking": self.fps_hand_tracking,
                        "tracking_ready": self.tracking_ready,
                    }


        SHARED_STATE = SharedState()


        def get_shared_state() -> SharedState:
            return SHARED_STATE
    ''',
    "src/hanami/hand_tracking.py": r'''
        """OpenCV + MediaPipe Tasks hand-tracking pipeline."""

        from __future__ import annotations

        import math
        import threading
        import time
        import urllib.request
        from pathlib import Path
        from typing import Dict, List, Tuple

        import cv2
        import mediapipe as mp

        from .config import (
            CAMERA_HEIGHT,
            CAMERA_INDEX,
            CAMERA_WIDTH,
            FIST_THRESHOLD,
            HAND_MODEL_PATH,
            HAND_MODEL_URL,
            HAND_TRACK_FPS_CAP,
            MAX_HANDS,
            OE_BETA,
            OE_DCUTOFF,
            OE_MIN_CUTOFF,
            OPEN_PALM_THRESHOLD,
            PINCH_STRENGTH_SCALE,
        )
        from .filters import OneEuroFilter
        from .shared_state import HandState, SharedState, get_shared_state

        HAND_CONNECTIONS = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
            (5, 9), (9, 13), (13, 17),
        ]


        class FrameBuffer:
            def __init__(self) -> None:
                self._lock = threading.Lock()
                self._frame = None

            def set(self, frame) -> None:
                with self._lock:
                    self._frame = frame.copy()

            def get(self):
                with self._lock:
                    return None if self._frame is None else self._frame.copy()


        def ensure_model(path: Path = HAND_MODEL_PATH, download: bool = True) -> Path:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size > 0:
                return path
            if not download:
                raise FileNotFoundError(f"Missing MediaPipe model: {path}")
            print(f"Downloading MediaPipe HandLandmarker model to {path} ...")
            urllib.request.urlretrieve(HAND_MODEL_URL, path)
            return path


        def _distance(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
            return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


        class HandTracker:
            """Background hand-tracking thread. Rendering reads only SharedState."""

            def __init__(
                self,
                shared_state: SharedState | None = None,
                frame_buffer: FrameBuffer | None = None,
                camera_index: int = CAMERA_INDEX,
            ) -> None:
                self.shared_state = shared_state or get_shared_state()
                self.frame_buffer = frame_buffer or FrameBuffer()
                self.camera_index = camera_index
                self._stop_event = threading.Event()
                self._thread: threading.Thread | None = None
                self._filters: Dict[Tuple[int, int, int], OneEuroFilter] = {}
                self._previous_positions: Dict[int, Tuple[float, float, float]] = {}

            def start(self) -> None:
                if self._thread and self._thread.is_alive():
                    return
                self._stop_event.clear()
                self._thread = threading.Thread(target=self._run, name="HanamiHandTracker", daemon=True)
                self._thread.start()

            def stop(self) -> None:
                self._stop_event.set()
                if self._thread:
                    self._thread.join(timeout=2.0)

            def _smooth_landmarks(self, slot: int, landmarks: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
                timestamp = time.perf_counter()
                out = []
                for landmark_index, point in enumerate(landmarks):
                    smoothed = []
                    for axis, value in enumerate(point):
                        key = (slot, landmark_index, axis)
                        if key not in self._filters:
                            self._filters[key] = OneEuroFilter(OE_MIN_CUTOFF, OE_BETA, OE_DCUTOFF)
                        smoothed.append(self._filters[key].apply(value, timestamp))
                    out.append(tuple(smoothed))
                return out

            def _make_hand_state(self, slot: int, label: str, landmarks) -> HandState:
                raw = [(lm.x, lm.y, lm.z) for lm in landmarks]
                pts = self._smooth_landmarks(slot, raw)
                wrist = pts[0]
                middle_mcp = pts[9]
                hand_size = max(_distance(wrist, middle_mcp), 1e-4)

                thumb_tip = pts[4]
                index_tip = pts[8]
                pinch_dist = _distance(thumb_tip, index_tip)
                pinch_strength = max(0.0, min(1.0, 1.0 - pinch_dist / (hand_size * PINCH_STRENGTH_SCALE)))

                palm_center = (
                    sum(pts[i][0] for i in [0, 5, 9, 13, 17]) / 5.0,
                    sum(pts[i][1] for i in [0, 5, 9, 13, 17]) / 5.0,
                    sum(pts[i][2] for i in [0, 5, 9, 13, 17]) / 5.0,
                )
                fingertip_distance = sum(_distance(pts[i], palm_center) for i in [4, 8, 12, 16, 20]) / 5.0
                normalized_tip_distance = fingertip_distance / hand_size
                is_fist = normalized_tip_distance < FIST_THRESHOLD
                is_open_palm = normalized_tip_distance > OPEN_PALM_THRESHOLD

                previous = self._previous_positions.get(slot, palm_center)
                velocity = (
                    palm_center[0] - previous[0],
                    palm_center[1] - previous[1],
                    palm_center[2] - previous[2],
                )
                self._previous_positions[slot] = palm_center

                return HandState(
                    present=True,
                    label=label,
                    landmarks=pts,
                    hand_size=hand_size,
                    pinch_strength=pinch_strength,
                    is_fist=is_fist,
                    is_open_palm=is_open_palm,
                    position=palm_center,
                    velocity=velocity,
                )

            def _draw_overlay(self, frame, hand_states: List[HandState]) -> None:
                height, width = frame.shape[:2]
                for hand in hand_states:
                    if not hand.present:
                        continue
                    points = [(int(x * width), int(y * height)) for x, y, _ in hand.landmarks]
                    for a, b in HAND_CONNECTIONS:
                        cv2.line(frame, points[a], points[b], (120, 255, 180), 2)
                    for point in points:
                        cv2.circle(frame, point, 4, (255, 190, 210), -1)
                    cv2.putText(
                        frame,
                        f"{hand.label} pinch={hand.pinch_strength:.2f} fist={hand.is_fist}",
                        (10, 30 + 28 * hand_states.index(hand)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                    )

            def _run(self) -> None:
                ensure_model()
                cap = cv2.VideoCapture(self.camera_index)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
                if not cap.isOpened():
                    self.shared_state.set_ready(False)
                    raise RuntimeError("Could not open webcam.")

                from mediapipe.tasks import python
                from mediapipe.tasks.python import vision

                options = vision.HandLandmarkerOptions(
                    base_options=python.BaseOptions(
                        model_asset_path=str(HAND_MODEL_PATH),
                        delegate=python.BaseOptions.Delegate.CPU,
                    ),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=MAX_HANDS,
                )

                frame_interval = 1.0 / HAND_TRACK_FPS_CAP
                fps = 0.0
                last_fps_time = time.perf_counter()
                frame_count = 0
                self.shared_state.set_ready(True)

                try:
                    with vision.HandLandmarker.create_from_options(options) as landmarker:
                        while not self._stop_event.is_set():
                            loop_start = time.perf_counter()
                            ok, frame = cap.read()
                            if not ok:
                                time.sleep(0.05)
                                continue

                            frame = cv2.flip(frame, 1)
                            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                            timestamp_ms = int(time.time() * 1000)
                            result = landmarker.detect_for_video(mp_image, timestamp_ms)

                            hands = []
                            for slot, landmarks in enumerate(result.hand_landmarks[:MAX_HANDS]):
                                handedness = result.handedness[slot][0].category_name if result.handedness else ""
                                hands.append(self._make_hand_state(slot, handedness, landmarks))

                            frame_count += 1
                            now = time.perf_counter()
                            if now - last_fps_time >= 1.0:
                                fps = frame_count / (now - last_fps_time)
                                frame_count = 0
                                last_fps_time = now

                            self._draw_overlay(frame, hands)
                            self.frame_buffer.set(frame)
                            self.shared_state.update(hands, "visible" if hands else "lost", fps)

                            elapsed = time.perf_counter() - loop_start
                            if elapsed < frame_interval:
                                time.sleep(frame_interval - elapsed)
                finally:
                    cap.release()
                    self.shared_state.set_ready(False)
    ''',
    "src/hanami/mapping.py": r'''
        """Math helpers for mapping hand coordinates into Hanami world space."""

        from __future__ import annotations

        from typing import Iterable, Tuple

        from .config import GRID_SIZE, HAND_SIZE_FAR, HAND_SIZE_NEAR, WORLD_X_RANGE, WORLD_Y_RANGE, WORLD_Z_FAR, WORLD_Z_NEAR


        def clamp(value: float, low: float, high: float) -> float:
            return max(low, min(high, value))


        def hand_to_world(point: Tuple[float, float, float], hand_size: float) -> Tuple[float, float, float]:
            x, y, _ = point
            world_x = (x - 0.5) * WORLD_X_RANGE
            world_y = (0.5 - y) * WORLD_Y_RANGE + 1.2
            depth_t = (clamp(hand_size, HAND_SIZE_FAR, HAND_SIZE_NEAR) - HAND_SIZE_FAR) / (HAND_SIZE_NEAR - HAND_SIZE_FAR)
            world_z = WORLD_Z_FAR + depth_t * (WORLD_Z_NEAR - WORLD_Z_FAR)
            return world_x, world_y, world_z


        def grid_snap(pos: Iterable[float], grid_size: float = GRID_SIZE) -> Tuple[float, float, float]:
            x, y, z = pos
            return (
                round(x / grid_size) * grid_size,
                round(y / grid_size) * grid_size,
                round(z / grid_size) * grid_size,
            )


        def face_adjacent(a: Iterable[float], b: Iterable[float], block_size: float = GRID_SIZE) -> bool:
            ax, ay, az = a
            bx, by, bz = b
            diffs = [abs(ax - bx), abs(ay - by), abs(az - bz)]
            touching_axes = sum(abs(d - block_size) < 1e-4 for d in diffs)
            aligned_axes = sum(d < 1e-4 for d in diffs)
            return touching_axes == 1 and aligned_axes == 2
    ''',
    "src/hanami/blocks.py": r'''
        """Grid-snapped block system for Hanami."""

        from __future__ import annotations

        import itertools
        import math
        from dataclasses import dataclass
        from typing import Dict, Optional, Tuple

        from ursina import Entity, Vec3, color, destroy

        from .config import BLOCK_SIZE, GRID_SIZE
        from .mapping import face_adjacent, grid_snap


        @dataclass
        class BlockRecord:
            id: int
            position: Tuple[float, float, float]
            color_name: str = "sakura"
            shape: str = "cube"


        BLOCK_COLORS = [
            color.rgb(255, 183, 212),
            color.rgb(118, 194, 175),
            color.rgb(255, 218, 121),
            color.rgb(132, 165, 246),
            color.rgb(245, 245, 245),
        ]


        class BlockSystem:
            def __init__(self) -> None:
                self.root = Entity(name="structure_root")
                self.records: Dict[int, BlockRecord] = {}
                self.entities: Dict[int, Entity] = {}
                self.connectors = []
                self._ids = itertools.count(1)

            def spawn(self, position: Tuple[float, float, float]) -> int:
                block_id = next(self._ids)
                tint = BLOCK_COLORS[block_id % len(BLOCK_COLORS)]
                entity = Entity(
                    parent=self.root,
                    model="cube",
                    color=tint,
                    scale=BLOCK_SIZE,
                    position=Vec3(*position),
                )
                self.records[block_id] = BlockRecord(block_id, tuple(position))
                self.entities[block_id] = entity
                return block_id

            def set_position(self, block_id: int, position: Tuple[float, float, float]) -> None:
                entity = self.entities.get(block_id)
                if not entity:
                    return
                entity.position = Vec3(*position)
                self.records[block_id].position = tuple(position)

            def drop_snap(self, block_id: int) -> None:
                entity = self.entities.get(block_id)
                if not entity:
                    return
                snapped = grid_snap(entity.position)
                self.set_position(block_id, snapped)
                self.rebuild_connectors()

            def nearest_block(self, position: Tuple[float, float, float], radius: float = 0.75) -> Optional[int]:
                px, py, pz = position
                best_id = None
                best_dist = radius
                for block_id, record in self.records.items():
                    bx, by, bz = record.position
                    dist = math.sqrt((px - bx) ** 2 + (py - by) ** 2 + (pz - bz) ** 2)
                    if dist < best_dist:
                        best_dist = dist
                        best_id = block_id
                return best_id

            def delete(self, block_id: int) -> None:
                entity = self.entities.pop(block_id, None)
                self.records.pop(block_id, None)
                if entity:
                    self._burst(entity.world_position)
                    destroy(entity)
                self.rebuild_connectors()

            def _burst(self, position: Vec3) -> None:
                for i in range(12):
                    piece = Entity(
                        model="sphere",
                        color=color.rgba(255, 190, 210, 180),
                        scale=0.035,
                        position=position,
                    )
                    piece.animate_position(
                        position + Vec3((i % 3 - 1) * 0.35, 0.25 + (i % 4) * 0.06, ((i * 2) % 3 - 1) * 0.35),
                        duration=0.28,
                    )
                    piece.fade_out(duration=0.28)
                    destroy(piece, delay=0.32)

            def rebuild_connectors(self) -> None:
                for connector in self.connectors:
                    destroy(connector)
                self.connectors.clear()
                items = list(self.records.items())
                for i in range(len(items)):
                    id_a, rec_a = items[i]
                    for id_b, rec_b in items[i + 1:]:
                        if face_adjacent(rec_a.position, rec_b.position, GRID_SIZE):
                            self._add_connector(id_a, id_b)

            def _add_connector(self, id_a: int, id_b: int) -> None:
                a = self.entities[id_a].position
                b = self.entities[id_b].position
                mid = (a + b) / 2
                diff = b - a
                scale = Vec3(0.06, 0.06, 0.06)
                if abs(diff.x) > 0:
                    scale.x = abs(diff.x)
                elif abs(diff.y) > 0:
                    scale.y = abs(diff.y)
                else:
                    scale.z = abs(diff.z)
                connector = Entity(parent=self.root, model="cube", color=color.rgba(255, 255, 255, 130), position=mid, scale=scale)
                self.connectors.append(connector)

            def scale_structure(self, factor: float) -> None:
                self.root.scale *= max(0.92, min(1.08, factor))

            def rotate_structure(self, degrees: float) -> None:
                self.root.rotation_y += max(-5.0, min(5.0, degrees))

            def count(self) -> int:
                return len(self.records)
    ''',
    "src/hanami/petals.py": r'''
        """Pooled cherry-blossom particle system."""

        from __future__ import annotations

        import math
        import random
        import time
        from dataclasses import dataclass
        from typing import Iterable, List, Tuple

        from ursina import Entity, Vec3, color

        from .blocks import BlockSystem
        from .config import (
            PETAL_COUNT,
            PETAL_DRIFT,
            PETAL_FLOOR_Y,
            PETAL_REPULSE,
            PETAL_REPULSE_RADIUS,
            PETAL_SETTLE_PAD,
            PETAL_SIZE,
            PETAL_SPAN_X,
            PETAL_SPAN_Z_FAR,
            PETAL_SPAN_Z_NEAR,
            PETAL_TOP_Y,
            PETAL_WIND,
        )

        PETAL_COLORS = [
            color.rgb(255, 183, 212),
            color.rgb(255, 209, 224),
            color.rgb(255, 160, 196),
            color.rgb(248, 200, 220),
        ]


        @dataclass
        class Petal:
            entity: Entity
            velocity: Vec3
            phase: float
            spin: float


        class PetalSystem:
            def __init__(self, count: int = PETAL_COUNT) -> None:
                self.petals: List[Petal] = []
                for _ in range(count):
                    entity = Entity(model="quad", color=random.choice(PETAL_COLORS), scale=PETAL_SIZE, transparent=True)
                    petal = Petal(entity=entity, velocity=Vec3(0, 0, 0), phase=random.random() * math.tau, spin=random.uniform(-80, 80))
                    self._respawn(petal, random_y=True)
                    self.petals.append(petal)

            def _respawn(self, petal: Petal, random_y: bool = False) -> None:
                petal.entity.position = Vec3(
                    random.uniform(-PETAL_SPAN_X / 2, PETAL_SPAN_X / 2),
                    random.uniform(PETAL_FLOOR_Y, PETAL_TOP_Y) if random_y else PETAL_TOP_Y,
                    random.uniform(PETAL_SPAN_Z_NEAR, PETAL_SPAN_Z_FAR),
                )
                petal.velocity = Vec3(0, 0, 0)

            def update(self, dt: float, hands: Iterable[Tuple[Vec3, float]], blocks: BlockSystem) -> None:
                now = time.perf_counter()
                block_positions = [entity.world_position for entity in blocks.entities.values()]
                for petal in self.petals:
                    pos = petal.entity.position
                    wind = Vec3(
                        PETAL_WIND * math.sin(now * 0.7 + petal.phase),
                        -PETAL_DRIFT,
                        PETAL_WIND * 0.5 * math.cos(now * 0.9 + petal.phase),
                    )
                    petal.velocity = wind

                    for hand_pos, hand_speed in hands:
                        delta = pos - hand_pos
                        dist2 = max(delta.length_squared(), 0.001)
                        if dist2 < PETAL_REPULSE_RADIUS * PETAL_REPULSE_RADIUS:
                            strength = min(PETAL_REPULSE, PETAL_REPULSE / dist2) * (0.35 + hand_speed)
                            petal.velocity += delta.normalized() * strength

                    pos += petal.velocity * dt

                    for block_pos in block_positions:
                        if abs(pos.x - block_pos.x) < 0.35 and abs(pos.z - block_pos.z) < 0.35:
                            rest_y = block_pos.y + PETAL_SETTLE_PAD
                            if pos.y < rest_y:
                                pos.y = rest_y

                    if pos.y < PETAL_FLOOR_Y:
                        self._respawn(petal)
                    else:
                        petal.entity.position = pos
                        petal.entity.rotation_y += petal.spin * dt
    ''',
    "src/hanami/pip_view.py": r'''
        """Picture-in-picture webcam overlay for the Ursina UI."""

        from __future__ import annotations

        import cv2
        from panda3d.core import Texture as PandaTexture
        from ursina import Entity, camera

        from .config import PIP_HEIGHT, PIP_WIDTH


        class PipView:
            def __init__(self, frame_buffer, width: int = PIP_WIDTH, height: int = PIP_HEIGHT) -> None:
                self.frame_buffer = frame_buffer
                self.width = width
                self.height = height
                self.texture = PandaTexture("hanami_webcam_pip")
                self.texture.setup2dTexture(width, height, PandaTexture.T_unsigned_byte, PandaTexture.F_rgb)
                self.quad = Entity(
                    parent=camera.ui,
                    model="quad",
                    texture=self.texture,
                    scale=(width / 1000.0, height / 1000.0),
                    position=(0.0, 0.38),
                    origin=(0.0, 0.5),
                    visible=True,
                )
                self.visible = True

            def update(self) -> None:
                if not self.visible:
                    return
                frame = self.frame_buffer.get()
                if frame is None:
                    return
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb = cv2.resize(rgb, (self.width, self.height))
                self.texture.setRamImage(rgb.tobytes())

            def toggle(self) -> None:
                self.visible = not self.visible
                self.quad.visible = self.visible
    ''',
    "src/hanami/app.py": r'''
        """Ursina scene and gesture-driven app controller."""

        from __future__ import annotations

        import math
        import time
        from typing import Optional

        from ursina import AmbientLight, DirectionalLight, Entity, Text, Vec3, application, camera, color, held_keys, time as ursina_time, window

        from .blocks import BlockSystem
        from .config import DELETE_HOLD_SECONDS, HAND_SPEED_SCALE, PINCH_OFF, PINCH_ON
        from .mapping import hand_to_world
        from .petals import PetalSystem
        from .pip_view import PipView


        class HanamiController(Entity):
            def __init__(self, shared_state, frame_buffer) -> None:
                super().__init__()
                self.shared_state = shared_state
                self.frame_buffer = frame_buffer
                self.blocks = BlockSystem()
                self.petals = PetalSystem()
                self.pip = PipView(frame_buffer)
                self.cursors = [
                    Entity(model="sphere", color=color.rgba(255, 210, 225, 210), scale=0.13, visible=False),
                    Entity(model="sphere", color=color.rgba(160, 220, 255, 210), scale=0.13, visible=False),
                ]
                self.active_block_id: Optional[int] = None
                self.pinching = False
                self.delete_target: Optional[int] = None
                self.delete_timer = 0.0
                self.previous_two_hand_distance: Optional[float] = None
                self.previous_two_hand_angle: Optional[float] = None
                self.show_status = True
                self.legend_visible = True
                self.legend_last_shown = time.perf_counter()
                self._setup_scene()

            def _setup_scene(self) -> None:
                window.title = "Hanami"
                window.borderless = False
                window.exit_button.visible = False
                camera.position = (0, 2.8, -8)
                camera.rotation_x = 18
                AmbientLight(color=color.rgba(120, 110, 130, 255))
                light = DirectionalLight()
                light.look_at(Vec3(-1, -2, 2))
                Entity(model="plane", scale=(9, 1, 7), position=(0, -1.05, 1.8), color=color.rgb(38, 44, 52))
                self.status_text = Text("", parent=camera.ui, position=(-0.86, 0.45), scale=0.8, color=color.white)
                self.legend_text = Text(
                    "Pinch: place/drag/drop | Fist: delete | Two hands: scale/rotate | Palm wave: petals | P: PiP | H: legend | F: FPS | Esc/Q: quit",
                    parent=camera.ui,
                    position=(-0.86, -0.46),
                    scale=0.72,
                    color=color.rgba(255, 245, 250, 220),
                )

            def input(self, key) -> None:
                if key in ("escape", "q"):
                    application.quit()
                elif key == "p":
                    self.pip.toggle()
                elif key == "h":
                    self.legend_visible = not self.legend_visible
                    self.legend_text.visible = self.legend_visible
                    self.legend_last_shown = time.perf_counter()
                elif key == "f":
                    self.show_status = not self.show_status
                    self.status_text.visible = self.show_status

            def _world_hand_positions(self, snapshot):
                out = []
                for slot, hand in enumerate(snapshot["hands"]):
                    if hand["present"] and hand["landmarks"]:
                        index_tip = hand["landmarks"][8]
                        world = Vec3(*hand_to_world(index_tip, hand["hand_size"]))
                        self.cursors[slot].visible = True
                        self.cursors[slot].position = world
                        speed = Vec3(*hand["velocity"]).length() * HAND_SPEED_SCALE
                        out.append((slot, hand, world, speed))
                    else:
                        self.cursors[slot].visible = False
                return out

            def _handle_primary_hand(self, hand_info, dt: float) -> None:
                if not hand_info:
                    if self.pinching and self.active_block_id is not None:
                        self.blocks.drop_snap(self.active_block_id)
                    self.pinching = False
                    self.active_block_id = None
                    return

                _, hand, world, _ = hand_info[0]
                pinch_strength = hand["pinch_strength"]
                if not self.pinching and pinch_strength >= PINCH_ON:
                    self.active_block_id = self.blocks.spawn(tuple(world))
                    self.pinching = True
                    self.legend_last_shown = time.perf_counter()
                    self.legend_text.visible = True
                elif self.pinching and pinch_strength <= PINCH_OFF:
                    if self.active_block_id is not None:
                        self.blocks.drop_snap(self.active_block_id)
                    self.active_block_id = None
                    self.pinching = False

                if self.pinching and self.active_block_id is not None:
                    self.blocks.set_position(self.active_block_id, tuple(world))

                if hand["is_fist"] and not self.pinching:
                    target = self.blocks.nearest_block(tuple(world))
                    if target == self.delete_target and target is not None:
                        self.delete_timer += dt
                    else:
                        self.delete_target = target
                        self.delete_timer = 0.0
                    if self.delete_target is not None and self.delete_timer >= DELETE_HOLD_SECONDS:
                        self.blocks.delete(self.delete_target)
                        self.delete_target = None
                        self.delete_timer = 0.0
                else:
                    self.delete_target = None
                    self.delete_timer = 0.0

            def _handle_two_hand_gestures(self, hand_info) -> None:
                if len(hand_info) < 2:
                    self.previous_two_hand_distance = None
                    self.previous_two_hand_angle = None
                    return
                a = hand_info[0][2]
                b = hand_info[1][2]
                delta = b - a
                distance = max(delta.length(), 0.001)
                angle = math.degrees(math.atan2(delta.z, delta.x))
                if self.previous_two_hand_distance is not None:
                    self.blocks.scale_structure(distance / self.previous_two_hand_distance)
                if self.previous_two_hand_angle is not None:
                    diff = angle - self.previous_two_hand_angle
                    if diff > 180:
                        diff -= 360
                    elif diff < -180:
                        diff += 360
                    self.blocks.rotate_structure(diff)
                self.previous_two_hand_distance = distance
                self.previous_two_hand_angle = angle

            def update(self) -> None:
                dt = ursina_time.dt
                snapshot = self.shared_state.snapshot()
                hand_info = self._world_hand_positions(snapshot)
                self._handle_primary_hand(hand_info, dt)
                self._handle_two_hand_gestures(hand_info)
                petal_hands = [(info[2], info[3]) for info in hand_info if info[1]["is_open_palm"] or info[3] > 0.2]
                self.petals.update(dt, petal_hands, self.blocks)
                self.pip.update()

                if self.show_status:
                    self.status_text.text = (
                        f"hands: {snapshot['detection_status']} | "
                        f"tracking fps: {snapshot['fps_hand_tracking']:.1f} | "
                        f"render fps: {(1 / dt if dt > 0 else 0):.1f} | "
                        f"blocks: {self.blocks.count()}"
                    )
                if self.legend_visible and time.perf_counter() - self.legend_last_shown > 5.0:
                    self.legend_text.visible = False
    ''',
    "scripts/download_hand_model.py": r'''
        from pathlib import Path
        import sys

        PROJECT_ROOT = Path(__file__).resolve().parents[1]
        SRC = PROJECT_ROOT / "src"
        sys.path.insert(0, str(SRC))

        from hanami.hand_tracking import ensure_model

        if __name__ == "__main__":
            path = ensure_model()
            print(f"Model ready: {path}")
    ''',
    "scripts/debug_hand_window.py": r'''
        """Standalone webcam + MediaPipe debug window."""

        from pathlib import Path
        import sys
        import time

        import cv2

        PROJECT_ROOT = Path(__file__).resolve().parents[1]
        SRC = PROJECT_ROOT / "src"
        sys.path.insert(0, str(SRC))

        from hanami.hand_tracking import FrameBuffer, HandTracker
        from hanami.shared_state import get_shared_state


        def main() -> None:
            shared_state = get_shared_state()
            frame_buffer = FrameBuffer()
            tracker = HandTracker(shared_state=shared_state, frame_buffer=frame_buffer)
            tracker.start()
            print("Hanami hand debug window running. Press q or Esc to quit.")
            try:
                while True:
                    frame = frame_buffer.get()
                    if frame is not None:
                        cv2.imshow("Hanami Hand Tracking Debug", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
                    time.sleep(0.005)
            finally:
                tracker.stop()
                cv2.destroyAllWindows()


        if __name__ == "__main__":
            main()
    ''',
    "scripts/run_hanami.py": r'''
        """Run the full Hanami desktop app."""

        from pathlib import Path
        import sys

        PROJECT_ROOT = Path(__file__).resolve().parents[1]
        SRC = PROJECT_ROOT / "src"
        sys.path.insert(0, str(SRC))

        from ursina import Ursina

        from hanami.app import HanamiController
        from hanami.hand_tracking import FrameBuffer, HandTracker, ensure_model
        from hanami.shared_state import get_shared_state


        def main() -> None:
            ensure_model()
            shared_state = get_shared_state()
            frame_buffer = FrameBuffer()
            tracker = HandTracker(shared_state=shared_state, frame_buffer=frame_buffer)
            tracker.start()
            app = Ursina()
            HanamiController(shared_state=shared_state, frame_buffer=frame_buffer)
            try:
                app.run()
            finally:
                tracker.stop()


        if __name__ == "__main__":
            main()
    ''',
    "scripts/check_install.py": r'''
        """Quick environment check after installing requirements."""

        import importlib

        for name in ["cv2", "mediapipe", "numpy", "ursina"]:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "installed")
            print(f"{name}: {version}")

        print("Hanami dependencies import successfully.")
    ''',
}


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    for relative_path, content in FILES.items():
        write_file(relative_path, content)
    (ROOT / "models").mkdir(exist_ok=True)
    print(f"Created Hanami project at {ROOT}")
    print(f"Wrote {len(FILES)} files.")


if __name__ == "__main__":
    main()
