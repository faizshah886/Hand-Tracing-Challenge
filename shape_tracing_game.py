import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import time
from playsound import playsound
import threading

# ------------------- Setup -------------------
bpoints = [deque(maxlen=1024)]
gpoints = [deque(maxlen=1024)]
rpoints = [deque(maxlen=1024)]
ypoints = [deque(maxlen=1024)]

blue_index = green_index = red_index = yellow_index = 0
colors = [(255,0,0),(0,255,0),(0,0,255),(0,255,255)]
colorIndex = 0

paintWindow = np.zeros((471,636,3), np.uint8) + 255
cv2.namedWindow('Paint', cv2.WINDOW_AUTOSIZE)

# ------------------- Shapes -------------------
def create_star(center=(320,250), size=80):
    points = []
    for i in range(5):
        angle = i*144*np.pi/180
        x = int(center[0] + size*np.cos(angle))
        y = int(center[1] + size*np.sin(angle))
        points.append([x,y])
    return np.array(points)

shapes = [
    {"name":"Circle", "points": cv2.ellipse2Poly((320,250),(80,80),0,0,360,1)},
    {"name":"Square", "points": np.array([[240,170],[400,170],[400,330],[240,330]])},
    {"name":"Triangle", "points": np.array([[320,150],[240,350],[400,350]])},
    {"name":"Apple", "points": np.array([[320,150],[370,200],[350,300],[290,300],[270,200]])},
    {"name":"Star", "points": create_star()}
]

current_shape_index = 0
score = 0
combo = 0
level = 1
shape_completed = False
timer_seconds = 60
start_time = time.time()
shape_start_time = time.time()

# ------------------- Functions -------------------
def play_sound_async(path):
    threading.Thread(target=playsound, args=(path,), daemon=True).start()

def draw_shapes(canvas, shape_points, color=(0,0,0), thickness=2):
    if len(shape_points)>1:
        for i in range(1,len(shape_points)):
            cv2.line(canvas, tuple(shape_points[i-1]), tuple(shape_points[i]), color, thickness)
        cv2.line(canvas, tuple(shape_points[-1]), tuple(shape_points[0]), color, thickness)

def check_shape_completion(traced_points, shape_points, threshold=25):
    traced = np.array(traced_points)
    shape = np.array(shape_points)
    if len(traced) < len(shape)//2: return False
    distances = np.linalg.norm(traced[:,None,:]-shape[None,:,:], axis=2)
    close_points = np.sum(distances<threshold)
    return close_points > len(shape)*0.7

def is_pinched(landmarks):
    return abs(landmarks[8][1]-landmarks[4][1])<30

def adjust_shape_for_level(shape_points, level):
    factor = 1 - (level-1)*0.05
    center = np.mean(shape_points, axis=0)
    new_points = ((shape_points-center)*factor + center).astype(int)
    return new_points

# ------------------- Mediapipe -------------------
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mpDraw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
ret = True
traced_points = []

while ret:
    ret, frame = cap.read()
    frame = cv2.flip(frame,1)
    framergb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ------------------- GUI Buttons -------------------
    cv2.rectangle(frame, (40,1), (140,65), (0,0,0), 2)
    cv2.rectangle(frame, (160,1), (255,65), (255,0,0), 2)
    cv2.rectangle(frame, (275,1), (370,65), (0,255,0), 2)
    cv2.rectangle(frame, (390,1), (485,65), (0,0,255), 2)
    cv2.rectangle(frame, (505,1), (600,65), (0,255,255), 2)
    cv2.putText(frame,"CLEAR",(49,33),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),2)
    cv2.putText(frame,"BLUE",(185,33),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),2)
    cv2.putText(frame,"GREEN",(298,33),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),2)
    cv2.putText(frame,"RED",(420,33),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),2)
    cv2.putText(frame,"YELLOW",(520,33),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),2)

    # ------------------- Current Shape -------------------
    shape = shapes[current_shape_index]
    adjusted_shape = adjust_shape_for_level(shape["points"], level)
    draw_shapes(frame, adjusted_shape, (0,0,0), 2)

    # ------------------- Timer -------------------
    elapsed = int(time.time()-start_time)
    remaining = timer_seconds - elapsed
    if remaining<=0:
        start_time = time.time()
        traced_points=[]
        shape_completed=False
        combo=0

    cv2.putText(frame,f"Score: {score}",(10,450),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),2)
    cv2.putText(frame,f"Combo: {combo}",(250,450),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),2)
    cv2.putText(frame,f"Level: {level}",(10,420),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),2)
    cv2.putText(frame,f"Time: {remaining}",(500,450),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),2)

    # ------------------- Hand Tracking -------------------
    result = hands.process(framergb)
    if result.multi_hand_landmarks:
        landmarks=[]
        for handslms in result.multi_hand_landmarks:
            for lm in handslms.landmark:
                lmx = int(lm.x*640)
                lmy = int(lm.y*480)
                landmarks.append([lmx,lmy])
            mpDraw.draw_landmarks(frame,handslms,mpHands.HAND_CONNECTIONS)

        fore_finger = (landmarks[8][0],landmarks[8][1])
        cv2.circle(frame,fore_finger,5,(0,255,0),-1)

        # Buttons
        if fore_finger[1]<=65:
            if 40<=fore_finger[0]<=140: traced_points=[]
            elif 160<=fore_finger[0]<=255: colorIndex=0
            elif 275<=fore_finger[0]<=370: colorIndex=1
            elif 390<=fore_finger[0]<=485: colorIndex=2
            elif 505<=fore_finger[0]<=600: colorIndex=3
        else:
            if not is_pinched(landmarks): traced_points.append(fore_finger)
            else: traced_points.append(None)
    else:
        traced_points.append(None)

    # ------------------- Draw traced points -------------------
    for i in range(1,len(traced_points)):
        if traced_points[i-1] is None or traced_points[i] is None: continue
        cv2.line(frame,traced_points[i-1],traced_points[i],colors[colorIndex],2)

    # ------------------- Shape Completion -------------------
    valid_points = [p for p in traced_points if p is not None]
    if not shape_completed and check_shape_completion(valid_points, adjusted_shape):
        shape_completed=True
        score+=1 + combo  # combo bonus
        combo+=1
        play_sound_async("success.mp3")
        traced_points=[]
        current_shape_index=(current_shape_index+1)%len(shapes)
        shape_start_time = time.time()

        # Increase level every 5 shapes
        if score % 5 == 0:
            level+=1
            timer_seconds = max(20, timer_seconds-5)

    cv2.imshow("Output",frame)
    cv2.imshow("Paint",paintWindow)

    if cv2.waitKey(1)&0xFF==ord('q'): break

cap.release()
cv2.destroyAllWindows()
