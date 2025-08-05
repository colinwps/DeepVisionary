import cv2
import numpy as np
import torch


def draw_boxes(image, boxes, labels, scores, class_names, score_threshold=0.5):
    """Draw bounding boxes, labels, and scores on the image."""
    image = image.copy()
    if isinstance(image, torch.Tensor):
        image = image.permute(1, 2, 0).numpy() * 255
        image = image.astype(np.uint8)

    h, w = image.shape[:2]
    colors = np.random.randint(0, 255, size=(len(class_names), 3), dtype=np.uint8)

    for box, label, score in zip(boxes, labels, scores):
        if score < score_threshold:
            continue
        x1, y1, x2, y2 = box.int().tolist()
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        color = colors[label].tolist()
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        text = f"{class_names[label]}: {score:.2f}"
        cv2.putText(image, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return image


def save_visualization(image, filename):
    """Save the visualized image."""
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(filename, image)