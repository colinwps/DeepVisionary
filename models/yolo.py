import torch
import torch.nn as nn
from .backbone import ResNetBackbone
from .neck import FPN
from .head import YOLOHead

class YOLO(nn.Module):
    def __init__(self, num_classes, anchors, anchor_masks, input_size):
        super(YOLO, self).__init__()
        self.backbone = ResNetBackbone()
        self.neck = FPN()
        self.head = YOLOHead(num_classes, anchors, anchor_masks)
        self.input_size = input_size

    def forward(self, x):
        features = self.backbone(x)
        features = self.neck(features)
        predictions = self.head(features)
        return predictions