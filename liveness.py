import face_recognition
import numpy as np
import cv2
import math

def eye_aspect_ratio(eye):
    # compute EAR for one eye given list of (x,y)
    A = np.linalg.norm(np.array(eye[1]) - np.array(eye[5]))
    B = np.linalg.norm(np.array(eye[2]) - np.array(eye[4]))
    C = np.linalg.norm(np.array(eye[0]) - np.array(eye[3]))
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)

def check_liveness_from_image(img_path, ear_threshold=0.20):
    img = face_recognition.load_image_file(img_path)
    landmarks_list = face_recognition.face_landmarks(img)
    if not landmarks_list:
        return False, "No face landmarks found"
    lm = landmarks_list[0]
    # left eye and right eye
    if 'left_eye' not in lm or 'right_eye' not in lm:
        return False, "Eyes not found"
    left = lm['left_eye']
    right = lm['right_eye']
    ear_left = eye_aspect_ratio(left)
    ear_right = eye_aspect_ratio(right)
    ear = (ear_left + ear_right) / 2.0
    # basic blink/liveness heuristic: if EAR in plausible range (not too high, not zero)
    if ear > 0.03 and ear < 0.35:
        # pass
        return True, {'ear': ear}
    else:
        return False, {'ear': ear}
