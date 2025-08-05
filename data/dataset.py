import torch
from torch.utils.data import Dataset
import os
import json
import cv2
import numpy as np
from .transforms import Compose, Resize, ToTensor, Normalize


class COCODataset(Dataset):
    def __init__(self, annotation_path, img_dir, input_size, transforms=None):
        self.img_dir = img_dir
        self.input_size = input_size
        self.transforms = transforms
        with open(annotation_path, 'r') as f:
            self.coco = json.load(f)
        self.images = self.coco['images']
        self.annotations = self.coco['annotations']
        self.img_to_anns = {img['id']: [] for img in self.images}
        for ann in self.annotations:
            self.img_to_anns[ann['image_id']].append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_info = self.images[idx]
        img_path = os.path.join(self.img_dir, img_info['file_name'])
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        annotations = self.img_to_anns[img_info['id']]
        boxes = []
        labels = []
        for ann in annotations:
            x, y, w, h = ann['bbox']
            boxes.append([x, y, x + w, y + h])
            labels.append(ann['category_id'])

        boxes = np.array(boxes, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)

        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.tensor([img_info['id']])
        }

        if self.transforms:
            img, target = self.transforms(img, target)

        return img, target