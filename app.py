"""
Enhanced Hand Tracing Game with Advanced Shape Recognition
A professional hand-tracking application using MediaPipe and OpenCV
with robust shape completion detection, scoring system, and anti-cheat logic.
"""

from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import time
import threading
from datetime import datetime
import logging
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Set
import json
import os
import math

# ===============================================================================
# CONFIGURATION AND SETUP
# ===============================================================================

app = Flask(__name__, static_folder='static')

# Ensure static directory exists
os.makedirs('static', exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ===============================================================================
# DATA CLASSES
# ===============================================================================

@dataclass
class GameConfig:
    """Game configuration parameters"""
    TIMER_SECONDS: int = 120
    MIN_COMPLETION_PERCENTAGE: float = 0.85
    PROXIMITY_THRESHOLD: int = 25
    MIN_TRACED_POINTS: int = 30
    COOLDOWN_SECONDS: float = 2.0
    MAX_TRACED_POINTS: int = 1024
    FRAME_WIDTH: int = 640
    FRAME_HEIGHT: int = 480
    POINTS_PER_LEVEL: int = 5
    MIN_SHAPE_POINTS: int = 50
    MIN_DRAWING_DURATION: float = 1.0  # seconds of actual drawing


@dataclass
class GameState:
    """Current game state"""
    score: int = 0
    level: int = 1
    current_shape_index: int = 0
    timer_seconds: int = 120
    start_time: float = 0
    is_paused: bool = False
    high_score: int = 0
    shapes_completed: int = 0
    drawing_start_time: Optional[float] = None
    total_drawing_time: float = 0.0
    last_hand_seen: float = 0


# ===============================================================================
# GLOBAL STATE MANAGEMENT (Thread-Safe)
# ===============================================================================

class ThreadSafeGame:
    def __init__(self):
        self.config = GameConfig()
        self.state = GameState()
        self.state.start_time = time.time()
        self.traced_points = deque(maxlen=self.config.MAX_TRACED_POINTS)
        self.last_completion_time = 0
        self.shape_validation_data = {
            'total_shape_points': 0,
            'matched_points': 0,
            'completion_percentage': 0.0,
            'min_distance': float('inf'),
            'avg_distance': 0.0,
            'drawing_duration': 0.0
        }
        self.lock = threading.Lock()
        self.current_color_index = 0

    def reset(self):
        with self.lock:
            self.traced_points.clear()
            self.last_completion_time = 0
            self.state = GameState()
            self.state.start_time = time.time()
            self.shape_validation_data = {
                'total_shape_points': 0,
                'matched_points': 0,
                'completion_percentage': 0.0,
                'min_distance': float('inf'),
                'avg_distance': 0.0,
                'drawing_duration': 0.0
            }
            self.current_color_index = 0

    def get_copy(self):
        with self.lock:
            return {
                'config': self.config,
                'state': self.state,
                'traced_points': list(self.traced_points),
                'validation': self.shape_validation_data.copy(),
                'color_index': self.current_color_index
            }

    def update_traced_point(self, point: Optional[Tuple[int, int]], is_drawing: bool):
        with self.lock:
            if is_drawing:
                self.traced_points.append(point)
                if self.state.drawing_start_time is None:
                    self.state.drawing_start_time = time.time()
            else:
                self.traced_points.append(None)
                self.state.drawing_start_time = None

    def advance_shape(self):
        with self.lock:
            current_shape = SHAPES[self.state.current_shape_index]
            points_earned = current_shape['difficulty'] * self.state.level
            self.state.score += points_earned
            self.state.shapes_completed += 1

            if self.state.score > self.state.high_score:
                self.state.high_score = self.state.score

            if self.state.shapes_completed % self.config.POINTS_PER_LEVEL == 0:
                self.state.level += 1

            self.state.current_shape_index = (self.state.current_shape_index + 1) % len(SHAPES)
            self.traced_points.clear()
            self.last_completion_time = time.time()
            self.state.drawing_start_time = None
            self.state.total_drawing_time = 0.0

    def update_validation(self, data: dict):
        with self.lock:
            self.shape_validation_data.update(data)

    def update_color(self, index: int):
        with self.lock:
            self.current_color_index = index % len(COLOR_OPTIONS)


# Global game instance
game = ThreadSafeGame()

# ===============================================================================
# COLOR DEFINITIONS
# ===============================================================================

COLORS = {
    'blue': (255, 0, 0),
    'green': (0, 255, 0),
    'red': (0, 0, 255),
    'yellow': (0, 255, 255),
    'white': (255, 255, 255),
    'black': (0, 0, 0),
    'orange': (0, 165, 255),
    'purple': (255, 0, 255),
    'gray': (128, 128, 128)
}

COLOR_OPTIONS = [
    COLORS['blue'],
    COLORS['green'],
    COLORS['red'],
    COLORS['yellow']
]

COLOR_NAMES = ["Blue", "Green", "Red", "Yellow"]

# ===============================================================================
# MEDIAPIPE SETUP
# ===============================================================================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Camera control
class CameraManager:
    def __init__(self):
        self.cap = None
        self.lock = threading.Lock()
        self.running = False

    def start(self):
        with self.lock:
            if self.running:
                return True
            try:
                # Try AVFoundation backend first (best for macOS)
                self.cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
                if not self.cap.isOpened():
                    logger.warning("AVFoundation failed, trying default backend...")
                    self.cap = cv2.VideoCapture(0)
                
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, game.config.FRAME_WIDTH)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, game.config.FRAME_HEIGHT)
                self.cap.set(cv2.CAP_PROP_FPS, 30)
                
                if not self.cap.isOpened():
                    logger.error("Failed to open camera")
                    return False
                
                # Wait for camera to warm up (macOS needs this after granting permission)
                for i in range(10):
                    ret, _ = self.cap.read()
                    if ret:
                        break
                    time.sleep(0.1)
                    logger.info(f"Waiting for camera to initialize... ({i+1}/10)")
                
                self.running = True
                logger.info("Camera started successfully")
                return True
            except Exception as e:
                logger.error(f"Camera start error: {e}")
                return False

    def read(self):
        with self.lock:
            if not self.running or self.cap is None:
                return False, None
            return self.cap.read()

    def release(self):
        with self.lock:
            if self.cap:
                self.cap.release()
            self.running = False


camera = CameraManager()

# ===============================================================================
# SHAPE GENERATION FUNCTIONS (ENHANCED)
# ===============================================================================

def create_circle(center: Tuple[int, int] = (320, 250), radius: int = 80, num_points: int = 100) -> np.ndarray:
    points = []
    for i in range(num_points):
        angle = (i / num_points) * 2 * np.pi
        x = int(center[0] + radius * np.cos(angle))
        y = int(center[1] + radius * np.sin(angle))
        points.append([x, y])
    return np.array(points)


def create_square(center: Tuple[int, int] = (320, 250), size: int = 160) -> np.ndarray:
    half = size // 2
    corners = [
        [center[0] - half, center[1] - half],
        [center[0] + half, center[1] - half],
        [center[0] + half, center[1] + half],
        [center[0] - half, center[1] + half]
    ]
    points = []
    steps = 40
    for i in range(4):
        start = corners[i]
        end = corners[(i + 1) % 4]
        for j in range(steps):
            t = j / steps
            x = int(start[0] + t * (end[0] - start[0]))
            y = int(start[1] + t * (end[1] - start[1]))
            points.append([x, y])
    return np.array(points)


def create_triangle(center: Tuple[int, int] = (320, 250), size: int = 160) -> np.ndarray:
    h = int(size * math.sqrt(3) / 2)
    vertices = [
        [center[0], center[1] - 2*h//3],
        [center[0] - size//2, center[1] + h//3],
        [center[0] + size//2, center[1] + h//3]
    ]
    points = []
    steps = 35
    for i in range(3):
        start = vertices[i]
        end = vertices[(i+1) % 3]
        for j in range(steps):
            t = j / steps
            x = int(start[0] + t * (end[0] - start[0]))
            y = int(start[1] + t * (end[1] - start[1]))
            points.append([x, y])
    return np.array(points)


def create_star(center: Tuple[int, int] = (320, 250), size: int = 80, points: int = 5) -> np.ndarray:
    pts = []
    for i in range(points * 2):
        angle = i * math.pi / points - math.pi/2
        r = size if i % 2 == 0 else size * 0.4
        x = int(center[0] + r * math.cos(angle))
        y = int(center[1] + r * math.sin(angle))
        pts.append([x, y])
    
    # Interpolate
    detailed = []
    interp = 20
    for i in range(len(pts)):
        s = pts[i]
        e = pts[(i+1) % len(pts)]
        for j in range(interp):
            t = j / interp
            x = int(s[0] + t * (e[0] - s[0]))
            y = int(s[1] + t * (e[1] - s[1]))
            detailed.append([x, y])
    return np.array(detailed)


def create_heart(center: Tuple[int, int] = (320, 250), size: int = 80) -> np.ndarray:
    points = []
    n = 120
    for i in range(n):
        t = (i / n) * 2 * math.pi
        x = 16 * (math.sin(t) ** 3)
        y = -(13 * math.cos(t) - 5 * math.cos(2*t) - 2 * math.cos(3*t) - math.cos(4*t))
        x = int(center[0] + x * size / 16)
        y = int(center[1] + y * size / 16)
        points.append([x, y])
    return np.array(points)


def create_pentagon(center: Tuple[int, int] = (320, 250), size: int = 80) -> np.ndarray:
    vertices = []
    for i in range(5):
        angle = i * 2 * math.pi / 5 - math.pi/2
        x = int(center[0] + size * math.cos(angle))
        y = int(center[1] + size * math.sin(angle))
        vertices.append([x, y])
    
    points = []
    steps = 25
    for i in range(5):
        s = vertices[i]
        e = vertices[(i+1) % 5]
        for j in range(steps):
            t = j / steps
            x = int(s[0] + t * (e[0] - s[0]))
            y = int(s[1] + t * (e[1] - s[1]))
            points.append([x, y])
    return np.array(points)


def create_hexagon(center: Tuple[int, int] = (320, 250), size: int = 80) -> np.ndarray:
    vertices = []
    for i in range(6):
        angle = i * 2 * math.pi / 6
        x = int(center[0] + size * math.cos(angle))
        y = int(center[1] + size * math.sin(angle))
        vertices.append([x, y])
    
    points = []
    steps = 22
    for i in range(6):
        s = vertices[i]
        e = vertices[(i+1) % 6]
        for j in range(steps):
            t = j / steps
            x = int(s[0] + t * (e[0] - s[0]))
            y = int(s[1] + t * (e[1] - s[1]))
            points.append([x, y])
    return np.array(points)


# Shape definitions with consistent point counts
SHAPES = [
    {"name": "Circle", "points": create_circle(), "difficulty": 1},
    {"name": "Square", "points": create_square(), "difficulty": 1},
    {"name": "Triangle", "points": create_triangle(), "difficulty": 2},
    {"name": "Star", "points": create_star(), "difficulty": 3},
    {"name": "Heart", "points": create_heart(), "difficulty": 3},
    {"name": "Pentagon", "points": create_pentagon(), "difficulty": 2},
    {"name": "Hexagon", "points": create_hexagon(), "difficulty": 2},
]

# Validate shape point counts
for shape in SHAPES:
    if len(shape["points"]) < game.config.MIN_SHAPE_POINTS:
        logger.warning(f"Shape {shape['name']} has too few points: {len(shape['points'])}")

# ===============================================================================
# CORE LOGIC FUNCTIONS
# ===============================================================================

def calculate_distance(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


def is_pinched(landmarks: List[List[int]], threshold: int = 30) -> bool:
    if len(landmarks) < 9:
        return False
    thumb = landmarks[4]
    index = landmarks[8]
    return calculate_distance(thumb, index) < threshold


def adjust_shape_for_level(shape_points: np.ndarray, level: int) -> np.ndarray:
    scale = max(0.55, 1.0 - (level - 1) * 0.06)
    center = np.mean(shape_points, axis=0)
    scaled = (shape_points - center) * scale + center
    return scaled.astype(int)


def check_shape_completion(traced: List[Tuple[int, int]], shape: np.ndarray, 
                          drawing_duration: float) -> Tuple[bool, Dict]:
    if len(traced) < game.config.MIN_TRACED_POINTS:
        return False, {'reason': 'too_few_points'}
    
    if drawing_duration < game.config.MIN_DRAWING_DURATION:
        return False, {'reason': 'too_fast'}

    traced_arr = np.array(traced)
    shape_arr = np.array(shape)
    
    matched = 0
    total_dist = 0.0
    min_dist = float('inf')
    
    for pt in shape_arr:
        dists = np.sqrt(np.sum((traced_arr - pt)**2, axis=1))
        min_d = np.min(dists)
        if min_d < game.config.PROXIMITY_THRESHOLD:
            matched += 1
        total_dist += min_d
        min_dist = min(min_dist, min_d)
    
    completion = matched / len(shape_arr)
    avg_dist = total_dist / len(shape_arr)
    
    is_complete = completion >= game.config.MIN_COMPLETION_PERCENTAGE
    
    validation = {
        'total_shape_points': len(shape_arr),
        'matched_points': matched,
        'completion_percentage': completion,
        'min_distance': min_dist,
        'avg_distance': avg_dist,
        'drawing_duration': drawing_duration,
        'traced_points_count': len(traced),
        'is_complete': is_complete
    }
    
    if is_complete:
        logger.info(f"✅ Shape completed! Completion: {completion:.1%}, Duration: {drawing_duration:.1f}s")
    else:
        logger.debug(f"❌ Shape incomplete. Completion: {completion:.1%}, MinDist: {min_dist:.1f}")
    
    return is_complete, validation


def draw_shape_outline(frame: np.ndarray, points: np.ndarray, color=(0,0,0), thickness=3):
    if len(points) < 2: return
    for i in range(len(points)):
        cv2.line(frame, tuple(points[i]), tuple(points[(i+1)%len(points)]), color, thickness, cv2.LINE_AA)


def draw_traced_path(frame: np.ndarray, points: List, color):
    valid = [p for p in points if p is not None]
    if len(valid) < 2: return
    for i in range(1, len(valid)):
        alpha = i / len(valid)
        thick = int(2 + alpha * 5)
        cv2.line(frame, valid[i-1], valid[i], color, thick, cv2.LINE_AA)


def draw_ui(frame: np.ndarray, game_copy: dict):
    state = game_copy['state']
    config = game_copy['config']
    validation = game_copy['validation']
    
    # Top UI bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0,0), (config.FRAME_WIDTH, 80), (245,245,245), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    
    # CLEAR button
    cv2.rectangle(frame, (40,12), (140,62), COLORS['black'], 3)
    cv2.putText(frame, "CLEAR", (52,45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS['black'], 2)
    
    # Color buttons
    btn_x = [160, 260, 360, 460]
    for i, x in enumerate(btn_x):
        col = COLOR_OPTIONS[i]
        thick = 5 if i == game_copy['color_index'] else 2
        cv2.rectangle(frame, (x,12), (x+80,62), col, thick)
        cv2.putText(frame, COLOR_NAMES[i][:3], (x+15,45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['black'], 2)
    
    # Info panel
    cv2.rectangle(frame, (0, config.FRAME_HEIGHT-75), (config.FRAME_WIDTH, config.FRAME_HEIGHT), (245,245,245), -1)
    
    # Score & Level
    cv2.putText(frame, f"Score: {state.score}", (20, config.FRAME_HEIGHT-45), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS['black'], 2)
    cv2.putText(frame, f"Level: {state.level}", (20, config.FRAME_HEIGHT-15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS['purple'], 2)
    
    # Timer
    elapsed = time.time() - state.start_time
    remaining = max(0, config.TIMER_SECONDS - elapsed)
    timer_color = COLORS['red'] if remaining < 20 else COLORS['black']
    cv2.putText(frame, f"Time: {int(remaining)}s", (450, config.FRAME_HEIGHT-55), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, timer_color, 2)
    
    # Current shape
    shape_name = SHAPES[state.current_shape_index]['name']
    cv2.putText(frame, f"Trace: {shape_name}", (220, config.FRAME_HEIGHT-55), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS['blue'], 2)
    
    # Progress
    comp = validation.get('completion_percentage', 0.0)
    cv2.putText(frame, f"Progress: {comp:.0%}", (220, config.FRAME_HEIGHT-20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS['green'], 2)
    
    # Progress bar
    if comp > 0:
        bar_w = int(400 * min(1.0, comp))
        cv2.rectangle(frame, (120,88), (520,102), COLORS['gray'], 2)
        cv2.rectangle(frame, (122,90), (122+bar_w,100), COLORS['green'], -1)


# ===============================================================================
# VIDEO GENERATION (MAIN LOOP)
# ===============================================================================

def generate_frames():
    if not camera.start():
        logger.error("Camera failed to start")
        return

    frame_count = 0
    last_check_time = 0

    while True:
        ret, frame = camera.read()
        if not ret:
            time.sleep(0.1)
            continue

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Get game state snapshot
        game_copy = game.get_copy()
        state = game_copy['state']
        config = game_copy['config']
        
        # Timer check
        if not state.is_paused:
            elapsed = time.time() - state.start_time
            if elapsed >= config.TIMER_SECONDS:
                game.reset()
                game_copy = game.get_copy()
                state = game_copy['state']

        # Draw UI
        draw_ui(frame, game_copy)

        # Current shape
        current_shape = SHAPES[state.current_shape_index]
        adjusted_shape = adjust_shape_for_level(current_shape["points"], state.level)
        draw_shape_outline(frame, adjusted_shape, COLORS['black'], 3)

        # Hand processing
        results = hands.process(frame_rgb)
        current_point = None
        is_drawing = False

        if results.multi_hand_landmarks:
            state.last_hand_seen = time.time()
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw hand
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )
                
                # Get landmarks
                landmarks = []
                for lm in hand_landmarks.landmark:
                    x = int(lm.x * config.FRAME_WIDTH)
                    y = int(lm.y * config.FRAME_HEIGHT)
                    landmarks.append([x, y])
                
                index_tip = tuple(landmarks[8])
                cv2.circle(frame, index_tip, 10, COLORS['white'], -1)
                cv2.circle(frame, index_tip, 12, COLOR_OPTIONS[game_copy['color_index']], 2)

                # UI interaction
                if index_tip[1] <= 80:
                    if 40 <= index_tip[0] <= 140:  # CLEAR
                        game.traced_points.clear()
                    elif 160 <= index_tip[0] <= 240:
                        game.update_color(0)
                    elif 260 <= index_tip[0] <= 340:
                        game.update_color(1)
                    elif 360 <= index_tip[0] <= 440:
                        game.update_color(2)
                    elif 460 <= index_tip[0] <= 540:
                        game.update_color(3)
                else:
                    # Drawing logic
                    if not is_pinched(landmarks):
                        current_point = index_tip
                        is_drawing = True

        # Update traced points
        game.update_traced_point(current_point, is_drawing)

        # Drawing duration tracking
        if is_drawing and state.drawing_start_time:
            state.total_drawing_time = time.time() - state.drawing_start_time
        elif not is_drawing:
            state.drawing_start_time = None

        # Draw traced path
        draw_traced_path(frame, game_copy['traced_points'], COLOR_OPTIONS[game_copy['color_index']])

        # Shape validation (with cooldown)
        now = time.time()
        if (now - game.last_completion_time > config.COOLDOWN_SECONDS and
            now - last_check_time > 0.3):  # Check 3x/sec
            
            valid_traced = [p for p in game_copy['traced_points'] if p is not None]
            if len(valid_traced) >= config.MIN_TRACED_POINTS:
                is_complete, validation = check_shape_completion(
                    valid_traced, adjusted_shape, state.total_drawing_time
                )
                game.update_validation(validation)
                
                if is_complete:
                    game.advance_shape()
            
            last_check_time = now

        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ret:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


# ===============================================================================
# FLASK ROUTES
# ===============================================================================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/state')
def api_state():
    g = game.get_copy()
    state = g['state']
    elapsed = time.time() - state.start_time
    return jsonify({
        'score': state.score,
        'level': state.level,
        'high_score': state.high_score,
        'current_shape': SHAPES[state.current_shape_index]['name'],
        'shapes_completed': state.shapes_completed,
        'time_remaining': max(0, game.config.TIMER_SECONDS - int(elapsed)),
        'completion': g['validation']['completion_percentage'],
        'is_paused': state.is_paused
    })


@app.route('/api/reset', methods=['POST'])
def api_reset():
    game.reset()
    return jsonify({'status': 'success'})


@app.route('/api/stats')
def api_stats():
    g = game.get_copy()
    return jsonify({
        'game': {
            'score': g['state'].score,
            'level': g['state'].level,
            'high_score': g['state'].high_score,
            'shapes_completed': g['state'].shapes_completed
        },
        'validation': g['validation'],
        'config': {
            'min_completion': game.config.MIN_COMPLETION_PERCENTAGE,
            'proximity': game.config.PROXIMITY_THRESHOLD,
            'min_points': game.config.MIN_TRACED_POINTS,
            'min_duration': game.config.MIN_DRAWING_DURATION
        }
    })


# ===============================================================================
# CLEANUP
# ===============================================================================

def cleanup():
    camera.release()
    hands.close()
    logger.info("Resources cleaned up")


import atexit
atexit.register(cleanup)

if __name__ == '__main__':
    logger.info("Starting Hand Tracing Game Server...")
    app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)                                      
                                            
                                            