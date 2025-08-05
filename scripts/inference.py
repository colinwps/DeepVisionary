import torch
import cv2
import yaml
import argparse
from models.yolo import YOLO
from data.transforms import Compose, Resize, ToTensor, Normalize
from utils.metrics import iou
from utils.visualization import draw_boxes, save_visualization


def nms(boxes, scores, iou_threshold=0.5):
    """Apply Non-Maximum Suppression."""
    if len(boxes) == 0:
        return boxes, scores

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort(descending=True)

    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break

        iou_matrix = iou(boxes[order[0:1]], boxes[order[1:]])
        mask = iou_matrix.squeeze() <= iou_threshold
        order = order[1:][mask]

    return boxes[keep], scores[keep]


def inference(image_path, config_path, checkpoint_path, output_path, class_names, device='cuda'):
    """Run inference on a single image."""
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    # Model
    model = YOLO(
        num_classes=cfg['model']['num_classes'],
        anchors=cfg['model']['anchors'],
        anchor_masks=cfg['model']['anchor_masks'],
        input_size=cfg['model']['input_size']
    ).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    # Transforms
    transforms = Compose([
        Resize(cfg['model']['input_size']),
        ToTensor(),
        Normalize()
    ])

    # Load and preprocess image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    orig_shape = image.shape[:2]
    image, _ = transforms(image, {})
    image = image.unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        predictions = model(image)

    # Post-process
    boxes, scores, classes = [], [], []
    for pred in predictions:
        pred = pred.view(-1, 5 + cfg['model']['num_classes'])
        box = pred[:, :4]
        score = pred[:, 4]
        cls = pred[:, 5:].argmax(dim=1)

        # Scale boxes back to original image size
        scale_x, scale_y = orig_shape[1] / cfg['model']['input_size'][0], orig_shape[0] / cfg['model']['input_size'][1]
        box[:, [0, 2]] *= scale_x
        box[:, [1, 3]] *= scale_y

        boxes.append(box)
        scores.append(score)
        classes.append(cls)

    boxes = torch.cat(boxes)
    scores = torch.cat(scores)
    classes = torch.cat(classes)

    # Apply NMS
    boxes, scores = nms(boxes, scores)

    # Visualize
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = draw_boxes(image, boxes, classes, scores, class_names)
    save_visualization(image, output_path)
    print(f"Results saved to {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--output', type=str, default='output.jpg', help='Path to output image')
    parser.add_argument('--device', type=str, default='cuda', help='Device to run inference on')
    args = parser.parse_args()

    # Example class names (replace with your dataset's classes)
    class_names = ['person', 'car', 'dog', ...]  # Update with actual class names
    inference(args.image, args.config, args.checkpoint, args.output, class_names, args.device)