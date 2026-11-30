import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cpu")

evaluation_transform = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

train_transform_augmented = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.RandomRotation(
        50,
        interpolation=transforms.InterpolationMode.NEAREST,
    ),
    transforms.RandomResizedCrop(
        200,
        scale=(0.9, 1.0),
        ratio=(0.9, 1.1),
        interpolation=transforms.InterpolationMode.BILINEAR,
    ),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


class HairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.hidden = nn.Linear(32 * 99 * 99, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool(nn.functional.relu(self.conv(x)))
        x = x.flatten(start_dim=1)
        x = nn.functional.relu(self.hidden(x))
        return self.output(x)


train_dataset = datasets.ImageFolder("data/train", transform=evaluation_transform)
evaluation_dataset = datasets.ImageFolder("data/test", transform=evaluation_transform)
print(train_dataset.class_to_idx, len(train_dataset), len(evaluation_dataset))

loader_generator = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(
    train_dataset,
    batch_size=20,
    shuffle=True,
    num_workers=0,
    generator=loader_generator,
)
evaluation_loader = DataLoader(
    evaluation_dataset,
    batch_size=20,
    shuffle=False,
    num_workers=0,
)

model = HairModel().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.002,
    momentum=0.8,
)

print("Q2 parameters:", sum(p.numel() for p in model.parameters()))


def run_epochs(num_epochs):
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "evaluation_loss": [],
        "evaluation_accuracy": [],
    }
    for epoch in range(num_epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += ((torch.sigmoid(logits) >= 0.5).float() == labels).sum().item()
            total += images.size(0)
        history["train_loss"].append(total_loss / total)
        history["train_accuracy"].append(correct / total)

        model.eval()
        total_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in evaluation_loader:
                images = images.to(device)
                labels = labels.float().unsqueeze(1).to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                total_loss += loss.item() * images.size(0)
                correct += ((torch.sigmoid(logits) >= 0.5).float() == labels).sum().item()
                total += images.size(0)
        history["evaluation_loss"].append(total_loss / total)
        history["evaluation_accuracy"].append(correct / total)

        print(
            f"Epoch {epoch + 1}/{num_epochs} "
            f"train_loss={history['train_loss'][-1]:.4f} "
            f"train_acc={history['train_accuracy'][-1]:.4f} "
            f"eval_loss={history['evaluation_loss'][-1]:.4f} "
            f"eval_acc={history['evaluation_accuracy'][-1]:.4f}"
        )
    return history


history_baseline = run_epochs(10)
with open("history_baseline.json", "w") as f:
    json.dump(history_baseline, f, indent=4)

train_dataset.transform = train_transform_augmented

history_augmented = run_epochs(10)
with open("history_augmented.json", "w") as f:
    json.dump(history_augmented, f, indent=4)

print("Q3 median train_accuracy:", round(float(np.median(history_baseline["train_accuracy"])), 2))
print("Q4 std train_loss:", round(float(np.std(history_baseline["train_loss"], ddof=0)), 3))
print("Q5 mean evaluation_loss (augmented):", round(float(np.mean(history_augmented["evaluation_loss"])), 3))
print("Q6 mean last 5 evaluation_accuracy (augmented):", round(float(np.mean(history_augmented["evaluation_accuracy"][5:])), 2))
