from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp

EYE_L_IDX = [33, 160, 158, 133, 153, 144]
EYE_R_IDX = [263, 385, 387, 362, 380, 373]

def ear_ratio(pts, idxs):
    a = np.linalg.norm(pts[idxs[1]] - pts[idxs[5]])
    b = np.linalg.norm(pts[idxs[2]] - pts[idxs[4]])
    c = np.linalg.norm(pts[idxs[0]] - pts[idxs[3]])
    return (a + b) / (2.0 * c + 1e-9)

def ear_series(video_path: str):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
    vals = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)
        if res.multi_face_landmarks:
            pts = np.array([[lm.x, lm.y] for lm in res.multi_face_landmarks[0].landmark], dtype=np.float32)
            le = ear_ratio(pts, EYE_L_IDX)
            re = ear_ratio(pts, EYE_R_IDX)
            vals.append((le + re) / 2.0)
    cap.release()
    return vals, fps

def calibrate_threshold(open_vid: str, blink_vid: str):
    open_vals, fps = ear_series(open_vid)
    blink_vals, _ = ear_series(blink_vid)
    if len(open_vals) == 0 or len(blink_vals) == 0:
        return None, fps
    open_m = float(np.mean(open_vals))
    blink_m = float(np.mean(blink_vals))
    thr = (open_m + blink_m) / 2.0
    return {'mean_open': open_m, 'mean_closed': blink_m, 'ear_thr': thr}, fps

def blink_stats(vals, fps, thr):
    if not vals or fps <= 0:
        return 0.0, 0.0
    is_closed = np.array(vals) < thr
    cnt = 0
    durations = []
    run = 0
    for v in is_closed:
        if v:
            run += 1
        elif run > 0:
            durations.append(run / fps)
            cnt += 1
            run = 0
    if run > 0:
        durations.append(run / fps); cnt += 1
    rate = (cnt / (len(vals) / fps)) * 60.0
    avg = float(np.mean(durations)) if durations else 0.0
    return rate, avg
