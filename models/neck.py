import torch
import torch.nn as nn

class FPN(nn.Module):
    def __init__(self):
        super(FPN, self).__init__()
        self.lat_layer3 = nn.Conv2d(256, 256, 1)
        self.lat_layer2 = nn.Conv2d(128, 256, 1)
        self.out_layer3 = nn.Conv2d(256, 256, 3, padding=1)
        self.out_layer2 = nn.Conv2d(256, 256, 3, padding=1)
        self.out_layer1 = nn.Conv2d(512, 256, 3, padding=1)

    def forward(self, features):
        c2, c3, c4 = features
        p4 = self.out_layer1(c4)
        p3 = self.out_layer3(self.lat_layer3(c3) + nn.functional.interpolate(p4, scale_factor=2))
        p2 = self.out_layer2(self.lat_layer2(c2) + nn.functional.interpolate(p3, scale_factor=2))
        return [p2, p3, p4]