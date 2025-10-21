import cv2
import mediapipe as mp

# Start webcam capture
cap = cv2.VideoCapture(0)

# MediaPipe hand modules
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

# Indices for finger tips
tip_ids = [4, 8, 12, 16, 20]

while True:
    success, img = cap.read()
    if not success:
        break

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    finger_count = 0
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)
            lm_list = []
            h, w, c = img.shape
            for id, lm in enumerate(handLms.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((cx, cy))
            # Thumb logic (x-axis comparison)
            if lm_list[tip_ids[0]][0] > lm_list[tip_ids[0] - 1][0]:
                finger_count += 1
            # Other fingers (y-axis comparison)
            for id in range(1, 5):
                if lm_list[tip_ids[id]][1] < lm_list[tip_ids[id] - 2][1]:
                    finger_count += 1

    # Show finger count in large blue text
    cv2.putText(img, str(finger_count), (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 0, 0), 3)

    # Display video in fullscreen
    cv2.namedWindow('Finger Counter', cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty('Finger Counter', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow('Finger Counter', img)

    # Exit with 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
