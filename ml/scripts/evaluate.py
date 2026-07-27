"""
evaluate.py — Evaluate trained SignBridge PyTorch model.

Generates classification report (Precision, Recall, F1) and visual confusion matrix.

Usage:
  python ml/scripts/evaluate.py
"""

import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from train import SignLanguageClassifier

def evaluate(dataset_path, model_path):
    if not os.path.exists(dataset_path) or not os.path.exists(model_path):
        print("Error: Dataset or model checkpoint file missing.")
        return

    data = torch.load(dataset_path)
    X_test, y_test = data["X_test"], data["y_test"]
    classes = data["classes"]
    num_classes = len(classes)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    checkpoint = torch.load(model_path, map_location=device)
    model = SignLanguageClassifier(num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    X_test = X_test.to(device)

    with torch.no_grad():
        outputs = model(X_test)
        _, preds = torch.max(outputs, 1)

    y_true = y_test.numpy()
    y_pred = preds.cpu().numpy()

    print("\n" + "=" * 60)
    print("  CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=classes))

    # Confusion Matrix (Pure Matplotlib)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(14, 12))
    cax = ax.matshow(cm, cmap=plt.cm.Blues)
    fig.colorbar(cax)

    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)

    plt.title("SignBridge — Model Confusion Matrix", pad=20)
    plt.xlabel("Predicted Sign")
    plt.ylabel("Actual Sign")
    plt.tight_layout()

    out_cm_path = os.path.join(os.path.dirname(model_path), "confusion_matrix.png")
    plt.savefig(out_cm_path)
    print(f"\n✓ Saved Confusion Matrix plot to: {out_cm_path}")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed", "dataset.pt"))
    parser.add_argument("--model", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "sign_bridge_bilstm.pth"))
    args = parser.parse_args()
    evaluate(args.dataset, args.model)
