# traffic_sign_hybrid/utils/nms.py

import numpy as np

def non_max_suppression(boxes, iou_threshold=0.5):
    """
    Perform Non-Maximum Suppression (NMS) on bounding boxes.
    boxes: list of tuples (x1, y1, x2, y2, score, class_id)
    iou_threshold: float
    Returns: filtered list of boxes
    """
    if len(boxes) == 0:
        return []

    # Separate boxes by class
    boxes_by_class = {}
    for b in boxes:
        cls = b[5]
        boxes_by_class.setdefault(cls, []).append(b)

    final_boxes = []
    for cls, cls_boxes in boxes_by_class.items():
        # Convert to numpy array
        arr = np.array(cls_boxes)
        x1 = arr[:, 0]
        y1 = arr[:, 1]
        x2 = arr[:, 2]
        y2 = arr[:, 3]
        scores = arr[:, 4]

        idxs = scores.argsort()[::-1]

        keep = []
        while len(idxs) > 0:
            i = idxs[0]
            keep.append(cls_boxes[i])

            xx1 = np.maximum(x1[i], x1[idxs[1:]])
            yy1 = np.maximum(y1[i], y1[idxs[1:]])
            xx2 = np.minimum(x2[i], x2[idxs[1:]])
            yy2 = np.minimum(y2[i], y2[idxs[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            area_i = (x2[i] - x1[i] + 1) * (y2[i] - y1[i] + 1)
            area_rest = (x2[idxs[1:]] - x1[idxs[1:]] + 1) * (y2[idxs[1:]] - y1[idxs[1:]] + 1)
            union = area_i + area_rest - inter

            iou = inter / union
            # Keep indices with IoU <= threshold
            idxs = idxs[np.where(iou <= iou_threshold)[0] + 1]
        final_boxes.extend(keep)

    return final_boxes