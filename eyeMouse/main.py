import cv2
import mediapipe as mp
import pyautogui
import time

# Initialize
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
screen_w, screen_h = pyautogui.size()

# Blink detection
blink_start = None
blink_threshold = 0.25
click_delay = 0.3
last_click = 0

# Webcam
cap = cv2.VideoCapture(0)

def get_eye_aspect_ratio(landmarks, eye_indices):
    left = landmarks[eye_indices[0]]
    right = landmarks[eye_indices[3]]
    top = landmarks[eye_indices[1]]
    bottom = landmarks[eye_indices[5]]

    hor = ((left.x - right.x)**2 + (left.y - right.y)**2) ** 0.5
    ver = ((top.x - bottom.x)**2 + (top.y - bottom.y)**2) ** 0.5
    return ver / hor

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    h, w, _ = frame.shape

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark

        # Get eye ratio for blink detection
        left_eye_indices = [362, 385, 387, 263, 373, 380]
        right_eye_indices = [33, 160, 158, 133, 153, 144]

        left_ear = get_eye_aspect_ratio(landmarks, left_eye_indices)
        right_ear = get_eye_aspect_ratio(landmarks, right_eye_indices)
        ear = (left_ear + right_ear) / 2

        # Get nose position for cursor movement
        nose_tip = landmarks[1]
        x = int(nose_tip.x * screen_w)
        y = int(nose_tip.y * screen_h)
        pyautogui.moveTo(x, y)

        # Blink detection and click
        if ear < blink_threshold:
            if blink_start is None:
                blink_start = time.time()
        else:
            if blink_start:
                blink_duration = time.time() - blink_start
                if time.time() - last_click > click_delay:
                    if blink_duration < 0.3:
                        pyautogui.click()  # Single blink
                    elif blink_duration >= 0.3:
                        pyautogui.doubleClick()  # Double blink
                    last_click = time.time()
            blink_start = None

    cv2.imshow("Eye Mouse", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
