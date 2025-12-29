# models/train_classifier.py

import os
import torch
import torchaudio
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from audio_cnn import AudioCNN

# ================= CONFIG =================

DATASET_DIR = "../dataset"
CLASSES = ["tight", "loose", "slip"]

SAMPLE_RATE = 2000
N_MELS = 64
BATCH_SIZE = 8
EPOCHS = 10
LR = 1e-3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================================

print(">>> train_classifier.py started")

class AudioDataset(Dataset):
    def __init__(self, root_dir):
        self.samples = []
        self.labels = []

        for idx, cls in enumerate(CLASSES):
            cls_dir = os.path.join(root_dir, cls)
            for file in os.listdir(cls_dir):
                if file.endswith(".wav"):
                    self.samples.append(os.path.join(cls_dir, file))
                    self.labels.append(idx)

        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_mels=N_MELS
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        wav_path = self.samples[idx]
        label = self.labels[idx]

        waveform, sr = torchaudio.load(wav_path)
        if sr != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(
                waveform, sr, SAMPLE_RATE
            )

        mel = self.mel(waveform)
        mel = torch.log(mel + 1e-6)

        mel = mel[:, :64, :64]  # fixed size
        return mel, label


def train():
    dataset = AudioDataset(DATASET_DIR)
    print("Number of samples:", len(dataset))

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = AudioCNN(num_classes=len(CLASSES)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = torch.nn.CrossEntropyLoss()

    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {total_loss:.4f}")

    torch.save(model.state_dict(), "../results/audio_cnn.pth")
    print("Saved model → results/audio_cnn.pth")

    evaluate(model, loader)


def evaluate(model, loader):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            out = model(x)
            preds = torch.argmax(out, dim=1).cpu().numpy()

            y_true.extend(y.numpy())
            y_pred.extend(preds)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASSES)

    disp.plot(cmap="Blues")
    plt.title("Contact Classification Confusion Matrix")
    plt.savefig("../results/confusion_matrix.png")
    plt.show()

    print("Saved confusion matrix → results/confusion_matrix.png")


if __name__ == "__main__":
    train()

        
