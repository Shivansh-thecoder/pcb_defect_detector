import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

DEFECT_NAMES = [
    'Open Circuit',
    'Short Circuit',
    'Mouse Bite',
    'Spur',
    'Copper Protrusion',
    'Pin Hole',
    'No Defect'
]

def evaluate_model(model, dataset, model_path='results/best_model.pth', batch_size=32):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images  = images.to(device)
            outputs = model(images)
            preds   = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = (all_preds == all_labels).mean() * 100
    print(f"\n=== Evaluation Results ===")
    print(f"Overall Accuracy: {accuracy:.1f}%")

    print(f"\n=== Per Class Accuracy ===")
    for i, name in enumerate(DEFECT_NAMES):
        mask = all_labels == i
        if mask.sum() > 0:
            cls_acc = (all_preds[mask] == all_labels[mask]).mean() * 100
            count   = mask.sum()
            print(f"{name:20s}: {cls_acc:.1f}%  ({count} samples)")

    labels_present = sorted(set(all_labels))
    print(f"\n=== Classification Report ===")
    print(classification_report(
        all_labels, all_preds,
        labels=labels_present,
        target_names=[DEFECT_NAMES[i] for i in labels_present],
        zero_division=0
    ))

    cm = confusion_matrix(all_labels, all_preds, labels=labels_present)
    present_names = [DEFECT_NAMES[i] for i in labels_present]

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=present_names,
                yticklabels=present_names,
                cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('results/confusion_matrix.png', dpi=150)
    print(f"Confusion matrix saved to results/confusion_matrix.png")

    return accuracy