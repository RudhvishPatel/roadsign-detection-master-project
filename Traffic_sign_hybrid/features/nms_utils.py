import numpy as np
from sklearn.cluster import DBSCAN


def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0]+boxA[2], boxB[0]+boxB[2])
    yB = min(boxA[1]+boxA[3], boxB[1]+boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    inter = interW * interH
    union = boxA[2]*boxA[3] + boxB[2]*boxB[3] - inter
    return inter / (union + 1e-5)


def soft_nms(detections, iou_threshold=0.5, sigma=0.5, score_thresh=0.001):
    """Soft-NMS: decay overlapping boxes' scores instead of hard removing."""
    dets = detections.copy()
    keep = []
    while dets:
        best = max(dets, key=lambda d: d['score'])
        dets.remove(best)
        keep.append(best)
        for d in dets:
            iou = compute_iou(best['bbox'], d['bbox'])
            if iou > iou_threshold:
                d['score'] *= np.exp(-(iou**2)/sigma)
        dets = [d for d in dets if d['score'] >= score_thresh]
    return keep


def merge_clusters(detections, eps=0.05, min_samples=1):
    """
    Cluster detections by center proximity then merge bounding boxes.
    """
    if not detections:
        return []

    centers = np.array([[d['bbox'][0]+d['bbox'][2]/2,
                         d['bbox'][1]+d['bbox'][3]/2]
                        for d in detections])
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(centers)

    merged = []
    for lbl in set(labels):
        idxs = np.where(labels == lbl)[0]
        bbs = [detections[i]['bbox'] for i in idxs]
        scores = [detections[i]['score'] for i in idxs]
        xs = [b[0] for b in bbs]; ys = [b[1] for b in bbs]
        x2s = [b[0]+b[2] for b in bbs]; y2s = [b[1]+b[3] for b in bbs]
        x1, y1 = min(xs), min(ys)
        x2, y2 = max(x2s), max(y2s)
        merged.append({
            'bbox': [x1, y1, x2-x1, y2-y1],
            'score': max(scores)
        })
    return merged