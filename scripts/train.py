import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml
from data.dataset import COCODataset
from data.transforms import Compose, Resize, ToTensor, Normalize
from models.yolo import YOLO
from utils.loss import YOLOLoss
from utils.logger import Logger


def train():
    with open('configs/config.yaml', 'r') as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg['training']['device'] if torch.cuda.is_available() else 'cpu')

    # Data
    transforms = Compose([
        Resize(cfg['model']['input_size']),
        ToTensor(),
        Normalize()
    ])
    train_dataset = COCODataset(
        cfg['data']['train_path'],
        cfg['data']['img_dir'],
        cfg['model']['input_size'],
        transforms
    )
    train_loader = DataLoader(train_dataset, batch_size=cfg['training']['batch_size'], shuffle=True)

    # Model
    model = YOLO(
        num_classes=cfg['model']['num_classes'],
        anchors=cfg['model']['anchors'],
        anchor_masks=cfg['model']['anchor_masks'],
        input_size=cfg['model']['input_size']
    ).to(device)

    # Optimizer and Loss
    optimizer = optim.Adam(model.parameters(), lr=cfg['training']['learning_rate'],
                           weight_decay=cfg['training']['weight_decay'])
    criterion = YOLOLoss(
        num_classes=cfg['model']['num_classes'],
        anchors=cfg['model']['anchors'],
        anchor_masks=cfg['model']['anchor_masks'],
        input_size=cfg['model']['input_size']
    )

    # Logger
    logger = Logger()

    # Training loop
    for epoch in range(cfg['training']['epochs']):
        model.train()
        total_loss = 0
        for images, targets in train_loader:
            images = images.to(device)
            for k in targets:
                targets[k] = targets[k].to(device)

            predictions = model(images)
            loss = criterion(predictions, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        logger.log(f'Epoch {epoch + 1}/{cfg["training"]["epochs"]}, Loss: {avg_loss:.4f}')


if __name__ == '__main__':
    train()