import cv2
import time
import numpy as np
import mediapipe as mp
import pyautogui
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands = 1,min_detection_confidence = 0.1,min_tracking_confidence = 0.7)
mp_drawing = mp.solutions.drawing_utils
SCROLL_SPEED = 100
SCROLL_DELAY = 1
CAM_WIDTH, CAM_HEIGHT = 640,480
def detect_gesture(landmarks, handedness):
    fingers = []
    tips = [
       mp_hands.HandLandmark.INDEX_FINGER_TIP,
       mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
       mp_hands.HandLandmark.RING_FINGER_TIP,
       mp_hands.HandLandmark.PINKY_TIP
    ]
    for tip in tips:
       if landmarks.landmark[tip].y<landmarks.landmark[tip -2].y:fingers.append(1)
       else:
           fingers.append(0)
    thumb_tip = landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip = landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]
    if handedness == 'Right':
        if thumb_tip.x < thumb_ip.x:
            fingers.append(1)
        else:
            fingers.append(0)
    else:
        if thumb_tip.x > thumb_ip.x:
            fingers.append(1)
        else:
            fingers.append(0)
    return sum(fingers)
cap = cv2.VideoCapture(0)
cap.set(3,CAM_WIDTH)
cap.set(4,CAM_HEIGHT)
last_scroll_time = time.time()
while True:
    success, frame = cap.read()
    if not success:
        break
    frame = cv2.flip(frame,1)
    rgb  = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    if result.multi_hand_landmarks and result.multi_handedness:
        for hand_landmarks, hand_info in zip(result.multi_hand_landmarks,result.multi_handness):
            mp_drawing.draw_landmarks(frame,hand_landmarks, mp_hands.HAND_CONNECTIONS)
            hand_label = hand_info.classification[0].label
            finger_count = detect_gesture(hand_landmarks,hand_label)
            current_time = time.time()
            if finger_count <=1 and current_time -last_scroll_time >SCROLL_DELAY:
                pyautogui.scroll(SCROLL_SPEED)
                last_scroll_time = current_time
                cv2.putText(frame,"SCROLL DOWN", (20,50), cv2.FONT_HERSHEY_SIMPLEX, 1,(0,0,255),2)
            elif finger_count >=4 and current_time -last_scroll_time >SCROLL_DELAY:
                pyautogui.scroll(-SCROLL_SPEED)
                last_scroll_time = current_time
                cv2.putText(frame,"SCROLL UP", (20,50), cv2.FONT_HERSHEY_SIMPLEX, 1,(0,0,255),2)
            cv2.putText(frame,f'Fingers : {finger_count}', (20,90),cv2.FONT_HERSHEY_SIMPLEX, 0.0, (255,255,255), 2)
    cv2.imshow("Hand Gesture Scroll ", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break
cap.release()
cv2.destroyAllWindows()