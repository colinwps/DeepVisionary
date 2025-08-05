import torch
import numpy as np
import cv2

class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img, target):
        for t in self.transforms:
            img, target = t(img, target)
        return img, target

class Resize:
    def __init__(self, size):
        self.size = size

    def __call__(self, img, target):
        h, w = img.shape[:2]
        img = cv2.resize(img, self.size)
        scale_x, scale_y = self.size[0] / w, self.size[1] / h
        if len(target['boxes']) > 0:
            target['boxes'][:, [0, 2]] *= scale_x
            target['boxes'][:, [1, 3]] *= scale_y
        return img, target

class ToTensor:
    def __call__(self, img, target):
        img = torch.from_numpy(img.transpose((2, 0, 1))).float() / 255.0
        target['boxes'] = torch.tensor(target['boxes'], dtype=torch.float32)
        target['labels'] = torch.tensor(target['labels'], dtype=torch.int64)
        return img, target

class Normalize:
    def __init__(self, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)

    def __call__(self, img, target):
        img = (img - self.mean[:, None, None]) / self.std[:, None, None]
        return img, target