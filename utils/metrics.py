import torch
import numpy as np
from collections import defaultdict


def iou(box1, box2):
    """Calculate IoU between two sets of boxes."""
    x1, y1, x2, y2 = box1[:, 0], box1[:, 1], box1[:, 2], box1[:, 3]
    x1g, y1g, x2g, y2g = box2[:, 0], box2[:, 1], box2[:, 2], box2[:, 3]

    xi1 = torch.max(x1[:, None], x1g)
    yi1 = torch.max(y1[:, None], y1g)
    xi2 = torch.min(x2[:, None], x2g)
    yi2 = torch.min(y2[:, None], y2g)

    inter_area = torch.clamp(xi2 - xi1, min=0) * torch.clamp(yi2 - yi1, min=0)
    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x2g - x1g) * (y2g - y1g)
    union_area = box1_area[:, None] + box2_area - inter_area

    return inter_area / (union_area + 1e-6)


class MAP:
    def __init__(self, num_classes, iou_thresholds=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]):
        self.num_classes = num_classes
        self.iou_thresholds = iou_thresholds
        self.reset()

    def reset(self):
        self.predictions = defaultdict(list)
        self.ground_truths = defaultdict(list)

    def update(self, preds, targets):
        """Update predictions and ground truths for mAP calculation."""
        for batch_idx in range(len(preds)):
            pred = preds[batch_idx]  # [num_boxes, (x1, y1, x2, y2, conf, cls)]
            target = targets[batch_idx]
            img_id = target['image_id'].item()

            if len(pred) > 0:
                for p in pred:
                    self.predictions[img_id].append({
                        'box': p[:4],
                        'score': p[4],
                        'class': int(p[5])
                    })

            for box, label in zip(target['boxes'], target['labels']):
                self.ground_truths[img_id].append({
                    'box': box,
                    'class': int(label)
                })

    def compute(self):
        """Compute mAP across all IoU thresholds."""
        aps = []
        for iou_th in self.iou_thresholds:
            ap = self._compute_ap(iou_th)
            aps.append(ap)
        return np.mean(aps)

    def _compute_ap(self, iou_th):
        aps = []
        for cls in range(self.num_classes):
            true_positives = []
            scores = []
            num_gt = 0

            for img_id in self.ground_truths:
                preds = [p for p in self.predictions[img_id] if p['class'] == cls]
                gts = [g for g in self.ground_truths[img_id] if g['class'] == cls]
                num_gt += len(gts)

                if not preds or not gts:
                    continue

                pred_boxes = torch.stack([p['box'] for p in preds])
                gt_boxes = torch.stack([g['box'] for g in gts])
                scores.extend([p['score'] for p in preds])

                iou_matrix = iou(pred_boxes, gt_boxes)
                max_iou, max_idx = iou_matrix.max(dim=1)

                assigned = set()
                for i, (iou_val, idx) in enumerate(zip(max_iou, max_idx)):
                    if iou_val >= iou_th and idx not in assigned:
                        true_positives.append(1)
                        assigned.add(idx)
                    else:
                        true_positives.append(0)

            if not true_positives:
                aps.append(0)
                continue

            true_positives = np.array(true_positives)
            scores = np.array(scores)
            indices = np.argsort(-scores)
            true_positives = true_positives[indices]

            precision = np.cumsum(true_positives) / (np.arange(len(true_positives)) + 1)
            recall = np.cumsum(true_positives) / (num_gt + 1e-6)
            ap = np.trapz(precision, recall)
            aps.append(ap)

        return np.mean(aps) if aps else 0