"""
train.py — Train 1D-CNN + BiLSTM Neural Network with Adaptive Sequence Length.

Usage:
  python ml/scripts/train.py
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

class SignLanguageClassifier(nn.Module):
    def __init__(self, num_classes, input_dim=75*3, hidden_dim=128, num_layers=2, dropout=0.3):
        super(SignLanguageClassifier, self).__init__()

        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        self.bilstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.fc_out = nn.Linear(64, num_classes)

    def forward(self, x):
        # x shape: (b, target_frames, 75, 3)
        b, seq_len, lm, coords = x.shape
        x = x.view(b, seq_len, lm * coords)  # (b, seq_len, 225)

        x = x.transpose(1, 2)  # (b, 225, seq_len)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = x.transpose(1, 2)  # (b, seq_len, 64)

        lstm_out, _ = self.bilstm(x)  # (b, seq_len, 256)
        pooled = torch.mean(lstm_out, dim=1)  # (b, 256)

        out = self.relu(self.fc1(pooled))
        out = self.dropout(out)
        out = self.fc_out(out)

        return out

def train_model(dataset_path, model_out_dir, epochs=50, batch_size=32, lr=0.001):
    if not os.path.exists(dataset_path):
        print(f"Error: Processed dataset not found at {dataset_path}")
        return

    print(f"Loading processed dataset from {dataset_path}...")
    data = torch.load(dataset_path)

    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]
    classes = data["classes"]
    target_frames = data.get("target_frames", 60)
    num_classes = len(classes)

    print(f"Dataset Loaded ({num_classes} classes, Sequence Length: {target_frames} frames):")
    print(f"  Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training using device: {device}")

    model = SignLanguageClassifier(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    os.makedirs(model_out_dir, exist_ok=True)
    best_model_path = os.path.join(model_out_dir, "sign_bridge_bilstm.pth")

    print(f"\nStarting training for {epochs} epochs...")
    print("=" * 60)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, correct_train, total_train = 0.0, 0, 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total_train += targets.size(0)
            correct_train += predicted.eq(targets).sum().item()

        scheduler.step()

        train_acc = 100.0 * correct_train / total_train
        avg_train_loss = train_loss / total_train

        model.eval()
        test_loss, correct_test, total_test = 0.0, 0, 0

        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                test_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                total_test += targets.size(0)
                correct_test += predicted.eq(targets).sum().item()

        test_acc = 100.0 * correct_test / total_test
        avg_test_loss = test_loss / total_test

        print(f"Epoch [{epoch:02d}/{epochs:02d}] "
              f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Test Loss: {avg_test_loss:.4f} | Test Acc: {test_acc:.2f}%")

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "label_map": data["label_map"],
                "target_frames": target_frames,
                "best_acc": best_acc,
                "epoch": epoch
            }, best_model_path)
            print(f"  ★ Best Model Saved! Test Accuracy: {best_acc:.2f}%")

    print("=" * 60)
    print(f"Training Complete! Best Test Accuracy: {best_acc:.2f}%")
    print(f"Saved Checkpoint: {best_model_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed", "dataset.pt"))
    parser.add_argument("--models", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()

    train_model(args.dataset, args.models, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
