import cv2
import mediapipe as mp
import random
import time
import math
import numpy as np

# ==========================================================
# py -3.11 -m pip install mediapipe==0.10.21 opencv-python numpy
#  py -3.11 "AI_Rock_Paper_Scissors.py"
# AI ROCK PAPER SCISSORS - KIDS COLOR PALETTE EDITION
# Hand tracking + countdown + random AI + Kid-Friendly Colors
# ==========================================================

# ---------------- MEDIAPIPE ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ---------------- GAME STATE ----------------
choices = ["Rock", "Paper", "Scissors"]

player_score = 0
ai_score = 0

player_move = "NONE"
ai_move = "NONE"
result = "PRESS PLAY TO START"

state = "READY"
countdown_start = 0
countdown = 3

# Mouse Interaction
mouse_x, mouse_y = -1, -1
mouse_clicked = False

# Layout Dimensions
CANVAS_WIDTH = 1280
CANVAS_HEIGHT = 720

# Play Button Coordinates
PLAY_BTN = (900, 610, 1180, 680)

# Camera-free Choice Buttons Coordinates
CHOICE_BUTTONS = {
    "Rock": (680, 610, 830, 680),
    "Paper": (850, 610, 1000, 680),
    "Scissors": (1020, 610, 1170, 680),
}

# ---------------- COLOR PALETTE (BGR Format) ----------------
# Bright, friendly arcade colors suitable for kids
COLOR_BG_DARK     = (245, 235, 220)  # Soft Sky/Cream Background
COLOR_CARD_BG     = (255, 255, 255)  # Clean Pure White Cards
COLOR_CARD_BORDER = (230, 140, 30)   # Bright Sky Blue Border

COLOR_CYAN        = (240, 100, 20)   # Vivid Electric Blue
COLOR_PURPLE      = (200, 70, 140)   # Playful Purple/Pink
COLOR_AMBER       = (30, 130, 255)   # Sunny Orange
COLOR_LIME        = (60, 200, 80)    # Bright Lime Green
COLOR_RED         = (80, 80, 255)    # Coral Red
COLOR_WHITE       = (255, 255, 255)  # Pure White
COLOR_GRAY        = (90, 80, 80)     # High-contrast Dark Slate
COLOR_DARK_GRAY   = (45, 40, 40)     # Dark Neutral

# ---------------- MOUSE CALLBACK ----------------
def mouse_event(event, x, y, flags, param):
    global mouse_x, mouse_y, mouse_clicked
    mouse_x, mouse_y = x, y
    if event == cv2.EVENT_LBUTTONDOWN:
        mouse_clicked = True

# ---------------- UI DRAWING HELPERS ----------------
def rounded_rect(img, p1, p2, color, radius=18, thickness=-1):
    x1, y1 = p1
    x2, y2 = p2
    r = min(radius, abs(x2 - x1) // 2, abs(y2 - y1) // 2)

    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        cv2.circle(img, (x1 + r, y1 + r), r, color, -1)
        cv2.circle(img, (x2 - r, y1 + r), r, color, -1)
        cv2.circle(img, (x1 + r, y2 - r), r, color, -1)
        cv2.circle(img, (x2 - r, y2 - r), r, color, -1)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness)

def draw_card(img, p1, p2, title=""):
    rounded_rect(img, p1, p2, COLOR_CARD_BG, radius=16, thickness=-1)
    rounded_rect(img, p1, p2, COLOR_CARD_BORDER, radius=16, thickness=3)
    if title:
        cv2.putText(img, title, (p1[0] + 20, p1[1] + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_GRAY, 2, cv2.LINE_AA)

def draw_button(img, p1, p2, text, is_hover, bg_color=COLOR_PURPLE, text_color=COLOR_WHITE):
    x1, y1 = p1
    x2, y2 = p2
    
    # Apply visual offset if hovered
    if is_hover:
        x1 -= 2; y1 -= 2; x2 += 2; y2 += 2
        bg_color = COLOR_LIME  # Switches to dynamic green when hovered for kids

    rounded_rect(img, (x1, y1), (x2, y2), bg_color, radius=14, thickness=-1)
    rounded_rect(img, (x1, y1), (x2, y2), COLOR_CARD_BORDER, radius=14, thickness=2)
    
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    tx = x1 + (x2 - x1 - tw) // 2
    ty = y1 + (y2 - y1 + th) // 2
    cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.75, text_color, 2, cv2.LINE_AA)

def point_in_rect(px, py, rect):
    x1, y1, x2, y2 = rect
    return x1 <= px <= x2 and y1 <= py <= y2

# ---------------- HAND GESTURE RECOGNITION ----------------
def detect_gesture(landmarks):
    # Landmark indices for finger tips and PIP joints
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    
    extended = []
    for tip, pip in zip(tips, pips):
        extended.append(landmarks[tip].y < landmarks[pip].y)
    
    count = sum(extended)
    
    if count == 0:
        return "Rock"
    elif count == 4:
        return "Paper"
    elif count == 2 and extended[0] and extended[1]:  # Index & Middle extended
        return "Scissors"
    return "UNKNOWN"

# ---------------- MAIN APPLICATION ----------------
def main():
    global mouse_clicked, player_score, ai_score, state, countdown_start
    global player_move, ai_move, result

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    cv2.namedWindow("Rock Paper Scissors")
    cv2.setMouseCallback("Rock Paper Scissors", mouse_event)

    while True:
        success, camera_frame = cap.read()
        camera_available = success and camera_frame is not None

        # Build Background
        frame = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), COLOR_BG_DARK, dtype=np.uint8)

        # Draw Top Header Bar
        rounded_rect(frame, (30, 20), (1250, 100), COLOR_CARD_BG, radius=16, thickness=-1)
        rounded_rect(frame, (30, 20), (1250, 100), COLOR_CARD_BORDER, radius=16, thickness=3)
        
        # Header Title
        cv2.putText(frame, "ROCK PAPER SCISSORS", (60, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, COLOR_CYAN, 3, cv2.LINE_AA)
        
        # Header Scoreboard
        score_str = f"PLAYER  {player_score}  :  {ai_score}  AI"
        (sw, _), _ = cv2.getTextSize(score_str, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.putText(frame, score_str, (1220 - sw, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_DARK_GRAY, 2, cv2.LINE_AA)

        # Hand Tracking Logic
        detected_move = "NONE"
        if camera_available:
            camera_frame = cv2.flip(camera_frame, 1)
            rgb_frame = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(
                        camera_frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                        mp_draw.DrawingSpec(color=(0, 210, 255), thickness=3, circle_radius=4),
                        mp_draw.DrawingSpec(color=COLOR_PURPLE, thickness=3)
                    )
                    detected_move = detect_gesture(hand_landmarks.landmark)

            # Embed Camera Feed into Canvas (Left Side)
            cam_resized = cv2.resize(camera_frame, (580, 435))
            frame[130:565, 40:620] = cam_resized
            rounded_rect(frame, (40, 130), (620, 565), COLOR_PURPLE, radius=8, thickness=3)
        else:
            # Fallback Card if Camera Unplugged/Unavailable
            draw_card(frame, (40, 130), (620, 565), "CAMERA FEED")
            cv2.putText(frame, "No Camera Detected", (180, 330),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_GRAY, 2, cv2.LINE_AA)
            cv2.putText(frame, "Use Choice Buttons Below", (160, 370),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_GRAY, 1, cv2.LINE_AA)

        # Draw Right Side Arena / AI Display Card
        draw_card(frame, (660, 130), (1240, 565), "GAME ARENA")

        # Handle Countdown Logic
        if state == "COUNTDOWN":
            elapsed = time.time() - countdown_start
            remaining = 3 - int(elapsed)

            if remaining > 0:
                cv2.putText(frame, str(remaining), (910, 330),
                            cv2.FONT_HERSHEY_SIMPLEX, 4.5, COLOR_AMBER, 8, cv2.LINE_AA)
            else:
                state = "EVALUATE"
                if camera_available and detected_move in choices:
                    player_move = detected_move
                elif player_move not in choices:
                    player_move = random.choice(choices)

                ai_move = random.choice(choices)

                if player_move == ai_move:
                    result = "IT'S A TIE!"
                elif (player_move == "Rock" and ai_move == "Scissors") or \
                     (player_move == "Paper" and ai_move == "Rock") or \
                     (player_move == "Scissors" and ai_move == "Paper"):
                    result = "YOU WIN!"
                    player_score += 1
                else:
                    result = "AI WINS!"
                    ai_score += 1

        # Render Arena Moves & Match Result
        if state in ["SHOW_RESULT", "EVALUATE"]:
            if state == "EVALUATE":
                state = "SHOW_RESULT"

            # Render Player Choice
            cv2.putText(frame, "YOU CHOSE", (720, 230),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_GRAY, 2, cv2.LINE_AA)
            cv2.putText(frame, player_move, (720, 275),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, COLOR_CYAN, 3, cv2.LINE_AA)

            # Render AI Choice
            cv2.putText(frame, "AI CHOSE", (1020, 230),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_GRAY, 2, cv2.LINE_AA)
            cv2.putText(frame, ai_move, (1020, 275),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, COLOR_PURPLE, 3, cv2.LINE_AA)

            # Render Game Outcome Banner
            res_color = COLOR_LIME if "WIN" in result else (COLOR_RED if "AI" in result else COLOR_AMBER)
            (rw, _), _ = cv2.getTextSize(result, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 4)
            rx = 660 + (580 - rw) // 2
            cv2.putText(frame, result, (rx, 420),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, res_color, 4, cv2.LINE_AA)

        elif state == "READY":
            cv2.putText(frame, "SHOW YOUR HAND TO CAMERA", (710, 310),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_CYAN, 2, cv2.LINE_AA)
            cv2.putText(frame, "OR USE BUTTONS TO PLAY", (735, 350),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_GRAY, 2, cv2.LINE_AA)

        # Draw Bottom Control Bar / Buttons
        rounded_rect(frame, (30, 585), (1250, 700), COLOR_CARD_BG, radius=16, thickness=-1)
        rounded_rect(frame, (30, 585), (1250, 700), COLOR_CARD_BORDER, radius=16, thickness=3)

        if camera_available:
            # Main "PLAY ROUND" Button
            px1, py1, px2, py2 = PLAY_BTN
            hover = point_in_rect(mouse_x, mouse_y, PLAY_BTN)
            draw_button(frame, (px1, py1), (px2, py2), "PLAY ROUND", hover, bg_color=COLOR_CYAN)

            if hover and mouse_clicked and state != "COUNTDOWN":
                state = "COUNTDOWN"
                countdown_start = time.time()
                player_move = "NONE"
                ai_move = "NONE"

            # Detected gesture indicator tag
            cv2.putText(frame, f"Detected: {detected_move}", (60, 645),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLOR_LIME if detected_move != "UNKNOWN" else COLOR_GRAY, 2, cv2.LINE_AA)
        else:
            # Manual Selection Buttons
            for choice, rect in CHOICE_BUTTONS.items():
                bx1, by1, bx2, by2 = rect
                hover = point_in_rect(mouse_x, mouse_y, rect)
                draw_button(frame, (bx1, by1), (bx2, by2), choice, hover, bg_color=COLOR_PURPLE)

                if hover and mouse_clicked and state != "COUNTDOWN":
                    player_move = choice
                    state = "COUNTDOWN"
                    countdown_start = time.time()

        # Reset single-click trigger
        mouse_clicked = False

        # Render Canvas
        cv2.imshow("Rock Paper Scissors", frame)

        # Exit keyboard handler
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
