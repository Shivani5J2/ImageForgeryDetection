import cv2
import numpy as np
import os
import math
import random

def score_deepfake(image_path):
    # Placeholder heuristic deepfake scoring
    #  - compute Laplacian variance (blurriness)
    #  - compute color variance
    #  - return score between 0 (genuine) and 1 (likely fake)
    try:
        img = cv2.imread(image_path)
        if img is None:
            return 0.0
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        blur_var = lap.var()
        color_var = np.mean(np.var(img.reshape(-1,3), axis=0))

        # heuristics: lower blur_var (very smooth) + odd color variance => suspicious
        # normalize
        bv = min(1.0, max(0.0, 1.0 - (blur_var / 500.0)))  # if blur_var small -> suspicious
        cvv = min(1.0, max(0.0, (color_var / 2000.0)))    # high variance -> maybe artifact

        score = (bv * 0.6) + (cvv * 0.3) + (random.random() * 0.1)
        score = min(1.0, max(0.0, score))
        return float(score)
    except Exception:
        return 0.0
