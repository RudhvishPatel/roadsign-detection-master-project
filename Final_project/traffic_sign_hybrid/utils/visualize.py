# traffic_sign_hybrid/utils/visualize.py

import cv2

def draw_boxes(image, boxes, class_names=None, color=(0, 255, 0), thickness=2):
    """
    Draw bounding boxes on an image.
    boxes: list of (x1, y1, x2, y2, score, class_id)
    class_names: list of class name strings, indexed by class_id
    """
    for (x1, y1, x2, y2, score, cls_id) in boxes:
        # Draw rectangle
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

        label = f"{cls_id}"
        if class_names and cls_id < len(class_names):
            label = class_names[cls_id]

        # Add confidence
        label = f"{label}: {score:.2f}"
        # Text position
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        text_x = x1
        text_y = y1 - 10 if y1 - 10 > 10 else y1 + 10

        # Draw filled rectangle behind text
        cv2.rectangle(
            image,
            (text_x, text_y - text_size[1]),
            (text_x + text_size[0], text_y),
            color,
            -1
        )
        # Put text in white
        cv2.putText(
            image, label, (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )
    return image