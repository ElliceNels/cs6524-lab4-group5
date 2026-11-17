import cv2 as cv
import numpy as np

FEATURE_PARAMS = dict(maxCorners=100, qualityLevel=0.01, minDistance=7, blockSize=7)
LK_PARAMS = dict(winSize=(21, 21), maxLevel=3,
                 criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03))
DIFF_THRESHOLD = 20
MIN_SPEED = 0.3
MIN_POINTS = 10
FB_THRESHOLD = 1.0


def motion_mask(prev_gray, gray):
    diff = cv.absdiff(cv.GaussianBlur(prev_gray, (5, 5), 0), cv.GaussianBlur(gray, (5, 5), 0))
    mask = (diff > DIFF_THRESHOLD).astype(np.uint8) * 255
    return cv.dilate(mask, np.ones((15, 15), np.uint8))


def optical_flow(in_path: str, out_path: str):
    """Track moving keypoints with Lucas-Kanade and write a video of the flow.

    Returns a list with one (positions, velocities) tuple per frame, in pixels and pixels/frame.
    """
    cap = cv.VideoCapture(in_path)
    ok, frame = cap.read()
    if not ok:
        raise FileNotFoundError(in_path)

    h, w = frame.shape[:2]
    fps = cap.get(cv.CAP_PROP_FPS) or 30
    writer = cv.VideoWriter(out_path, cv.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    prev_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    p0 = np.empty((0, 1, 2), np.float32)
    results = [(np.empty((0, 2)), np.empty((0, 2)))]
    writer.write(frame)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # Only seed features where something moved, so the static background is ignored
        if len(p0) < MIN_POINTS:
            new = cv.goodFeaturesToTrack(prev_gray, mask=motion_mask(prev_gray, gray), **FEATURE_PARAMS)
            if new is not None:
                p0 = np.concatenate([p0, new.astype(np.float32)])

        positions, velocities = np.empty((0, 2)), np.empty((0, 2))
        if len(p0) > 0:
            p1, status, _ = cv.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **LK_PARAMS)
            # Tracking back to the previous frame rejects points sliding along edges
            p0r, status_r, _ = cv.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, **LK_PARAMS)
            new, old = p1.reshape(-1, 2), p0.reshape(-1, 2)
            fb_error = np.linalg.norm(p0r.reshape(-1, 2) - old, axis=1)
            # Stationary points are background or got stuck on the occluder's edge
            good = ((status.ravel() == 1) & (status_r.ravel() == 1) & (fb_error < FB_THRESHOLD)
                    & (np.linalg.norm(new - old, axis=1) > MIN_SPEED))
            new, old = new[good], old[good]
            positions, velocities = new, new - old

            for (x1, y1), (x0, y0) in zip(new, old):
                cv.arrowedLine(frame, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 0), 2)
                cv.circle(frame, (int(x1), int(y1)), 3, (0, 0, 255), -1)
            p0 = new.reshape(-1, 1, 2)

        results.append((positions, velocities))
        writer.write(frame)
        prev_gray = gray

    cap.release()
    writer.release()
    return results
