import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import math
import time

# config
FRAME_REDUCTION = 100 # reduce the frame region for cursor mapping (px)
SMOOTHING = 5 # higher -> smoother cursor
PINCH_THRESHOLD = 50 # pixel distance threshold for thumb-index pinch (tweak per camera)
RIGHT_PINCH_THRESHOLD = 60 # for index-middle pinch
SCROLL_SENSITIVITY = 0.20 # multiplier for scroll
CLICK_DEBOUNCE = 0.20 # seconds between repeated click actions

# Initialize mediapipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6, min_tracking_confidence=0.6)

# Screen and camera setup
screen_w, screen_h = pyautogui.size()
cam_w, cam_h = 0, 0
cap = cv2.VideoCapture(0)
cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# state variables
prev_x, prev_y = 0, 0
smooth_x, smooth_y = 0, 0
pinch_active = False
dragging = False
last_click_time = 0
last_right_click_time = 0
last_scroll_time = 0
scroll_anchor = None # y position anchor for scroll gesture

def distance(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

print("AI Virtual Mouse starting... Press 'q' to quit.")

while True:
    success, frame = cap.read()
    if not success:
        break

    # Flip so it feels like a mirror
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        # Draw landmarks
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        
        # landmark indices: thumb tip = 4, index tip = 8, middle tip = 12
        lm_list = []
        for id, lm in enumerate(hand_landmarks.landmark):
            h, w, c = frame.shape
            cx, cy = int(lm.x*w), int(lm.y*h)
            lm_list.append([id, cx, cy])

        # r-pion for mapping (optional): crop edges for more comfortable control
        # Map camera coords to screen coords
        # "cam" refers to index tip
        idx_tip = lm_list[8]
        right_bound = cam_w - FRAME_REDUCTION
        left_bound = FRAME_REDUCTION
        top_bound = FRAME_REDUCTION
        bottom_bound = cam_h - FRAME_REDUCTION

        x_cam = np.clip(idx_tip[1], left_bound, right_bound)
        y_cam = np.clip(idx_tip[2], top_bound, bottom_bound)

        # Interpolate to screen size
        x_screen = np.interp(x_cam, (left_bound, right_bound), (0, screen_w))
        y_screen = np.interp(y_cam, (top_bound, bottom_bound), (0, screen_h))

        # Smooth the movement
        smooth_x = prev_x + (x_screen - prev_x) / SMOOTHING
        smooth_y = prev_y + (y_screen - prev_y) / SMOOTHING
        prev_x, prev_y = smooth_x, smooth_y

        # Move mouse
        pyautogui.moveTo(smooth_x, smooth_y, duration=0)
        
        # Check pinch (left click / drag)
        thumb_tip = lm_list[4]
        pinch_dist = distance(thumb_tip, idx_tip)
        now = time.time()
        
        if pinch_dist < PINCH_THRESHOLD:
            if not pinch_active:
                pinch_active = True
                pinch_start_time = now
                pinch_start_pos = (smooth_x, smooth_y)
                pyautogui.mouseDown()
                dragging = True
                cv2.putText(frame, "Pinch start - potential drag", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
            else:
                cv2.putText(frame, "Dragging", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
        else:
            if pinch_active:
                pinch_active = False
                pyautogui.mouseUp()
                
                # Check if it was a quick click (short duration) to perform click
                if dragging and now - pinch_start_time < 0.6 and distance(pinch_start_pos, (smooth_x, smooth_y)) < 20:
                    pyautogui.click()
                    last_click_time = now
                
                else:
                    cv2.putText(frame, "Drag released", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
            
            dragging = False
            
        # RIGHT CLICK: index + middle pinch
        idx_tip = lm_list[8]
        middle_tip = lm_list[12]
        right_pinch_dist = distance(idx_tip, middle_tip)

        if right_pinch_dist < RIGHT_PINCH_THRESHOLD:
            if now - last_right_click_time > CLICK_DEBOUNCE:
                pyautogui.rightClick()
                last_right_click_time = now
                cv2.putText(frame, "Right Click", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        # SCROLL: if index and middle are both up and separated (distance > threshold)
        # then vertical movement of their midpoint controls scroll
        fingers_separated = right_pinch_dist > 80 # tweak
        if fingers_separated:
            idx_mid_x, idx_mid_y = (idx_tip[1]+middle_tip[1])//2, (idx_tip[2]+middle_tip[2])//2
            if scroll_anchor is None:
                scroll_anchor = idx_mid_y
                last_scroll_time = now
            else:
                dy = scroll_anchor - idx_mid_y # positive when moving up
                
                if abs(dy) > 10 and now - last_scroll_time > 0.05:
                    scroll_amount = int(dy / 10 * SCROLL_SENSITIVITY) # positive = up
                    pyautogui.scroll(scroll_amount)
                    last_scroll_time = now
                    # update anchor gradually so it doesn't runaway
                    scroll_anchor += scroll_amount
                    cv2.putText(frame, f"Scrolling (scroll_amount)", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,128,255), 2)

        else:
            scroll_anchor = None
            
        # display helpful on-screen info
        cv2.rectangle(frame, (5,5), (260,160), (0,0,0), cv2.FILLED)
        cv2.putText(frame, "AI Virtual Mouse", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(frame, "Index->move", (10,45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
        cv2.putText(frame, "Pinch thumb-index -> click/drag", (10,70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
        cv2.putText(frame, "Pinch index-middle pinch -> right click", (10,95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
        cv2.putText(frame, "Index-Middle apart & move vertically -> scroll", (10,120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

    # Show
    cv2.imshow("AI Virtual Mouse", frame)
    key = cv2.waitKey(1)
    if key & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()