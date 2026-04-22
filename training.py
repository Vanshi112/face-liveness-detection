import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, ConcatDataset
from torchvision import transforms
from PIL import Image
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from liveliness_classification import LivenessNet

parser = argparse.ArgumentParser()
parser.add_argument('--mode', type=str, default='train')
parser.add_argument('--model_path', type=str, default='best_model.pth')
args = parser.parse_args()


CASIA_PATH = "./dataset/casia"
OULU_PATH  = "./dataset/oulu"
class FaceDataset(Dataset):
    def __init__(self, root, transform=None):
        self.samples = []
        self.transform = transform

        for label, folder in enumerate(['live', 'spoof']):
            folder_path = os.path.join(root, folder)

            if not os.path.exists(folder_path):
                raise FileNotFoundError(f" Missing folder: {folder_path}")

            for img_name in os.listdir(folder_path):
                path = os.path.join(folder_path, img_name)

                if path.lower().endswith(('.jpg', '.png', '.jpeg')):
                    self.samples.append((path, label))

        if len(self.samples) == 0:
            raise RuntimeError(f" No images found in {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        img = Image.open(path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, label

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def build_loader():

    casia_dataset = FaceDataset(CASIA_PATH, transform)
    oulu_dataset  = FaceDataset(OULU_PATH, transform)

    combined = ConcatDataset([casia_dataset, oulu_dataset])

    loader = DataLoader(
        combined,
        batch_size=16,    
        shuffle=True,
        num_workers=0 
     )

    print(f"CASIA samples: {len(casia_dataset)}")
    print(f" OULU samples: {len(oulu_dataset)}")
    print(f" TOTAL samples: {len(combined)}")

    return loader

def train(model, loader, device, model_path):

    model.train()

    criterion_cls = nn.BCEWithLogitsLoss()
    criterion_depth = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(10):

        total_loss = 0

        for imgs, labels in loader:

            imgs = imgs.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            pred, depth_map = model(imgs)
            loss_cls = criterion_cls(pred, labels)
            fake_depth = torch.zeros_like(depth_map).to(device)
            loss_depth = criterion_depth(depth_map, fake_depth)

            loss = loss_cls + 0.3 * loss_depth

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1} Loss: {total_loss:.4f}")

    torch.save(model.state_dict(), model_path)
    print(" Model saved!")

def evaluate(model, loader, device):

    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for imgs, labels in loader:

            imgs = imgs.to(device)

            outputs, _ = model(imgs)
            probs = torch.sigmoid(outputs)

            preds = (probs > 0.5).int().cpu().numpy()

            y_pred.extend(preds.flatten())
            y_true.extend(labels.numpy())

    cm = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm.ravel()

    acc = (TP + TN) / (TP + TN + FP + FN + 1e-6)
    APCER = FP / (FP + TN + 1e-6)
    BPCER = FN / (FN + TP + 1e-6)
    ACER = (APCER + BPCER) / 2

    print("\n===== RESULTS =====")
    print(f"ACC: {acc:.4f}")
    print(f"APCER: {APCER:.4f}")
    print(f"BPCER: {BPCER:.4f}")
    print(f"ACER: {ACER:.4f}")

    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title("CASIA + OULU")
    plt.savefig("cm_combined.png")
    plt.close()

    print(" Confusionmtrx")

def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Using device:", device)

    loader = build_loader()

    model = LivenessNet(pretrained=True).to(device)

    if args.mode == "train":
        train(model, loader, device, args.model_path)
        evaluate(model, loader, device)

    elif args.mode == "test":
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        evaluate(model, loader, device)

if __name__ == "__main__":
    main()