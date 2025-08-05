import torch
import torch.nn as nn

class YOLOHead(nn.Module):
    def __init__(self, num_classes, anchors, anchor_masks):
        super(YOLOHead, self).__init__()
        self.num_classes = num_classes
        self.anchors = anchors
        self.anchor_masks = anchor_masks
        self.num_outputs = 3 * (5 + num_classes)  # 3 anchors per scale, each with (x, y, w, h, conf, classes)
        self.conv1 = nn.Conv2d(256, self.num_outputs, 1)
        self.conv2 = nn.Conv2d(256, self.num_outputs, 1)
        self.conv3 = nn.Conv2d(256, self.num_outputs, 1)

    def forward(self, features):
        p2, p3, p4 = features
        out1 = self.conv1(p2)
        out2 = self.conv2(p3)
        out3 = self.conv3(p4)
        return [out1, out2, out3]