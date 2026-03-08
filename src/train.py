import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split


def get_class_weights(dataset, num_classes, device):
    # extract labels only — no image loading
    labels = [s[1] for s in dataset.samples]
    counts = torch.zeros(num_classes)
    for l in labels:
        counts[l] += 1
    print(f"\nClass distribution:")
    for i, count in enumerate(counts):
        print(f"  Class {i}: {int(count)} samples")
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * num_classes
    return weights.to(device)


def train_model(model, dataset, epochs=40, batch_size=32, lr=0.0003):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on: {device}")
    model = model.to(device)

    train_size = int(0.8 * len(dataset))
    val_size   = len(dataset) - train_size
    train_data, val_data = random_split(dataset, [train_size, val_size])
    print(f"Train: {train_size} | Val: {val_size}")

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_data,   batch_size=batch_size, shuffle=False)

    weights   = get_class_weights(dataset, num_classes=7, device=device)
    print(f"\nClass weights: {weights.cpu().numpy().round(3)}")
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=3, factor=0.5
    )

    best_val_acc = 0.0

    for epoch in range(epochs):

        model.train()
        train_loss    = 0.0
        train_correct = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss    += loss.item()
            predicted      = outputs.argmax(dim=1)
            train_correct += (predicted == labels).sum().item()

        model.eval()
        val_loss    = 0.0
        val_correct = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images  = images.to(device)
                labels  = labels.to(device)
                outputs = model(images)
                loss    = criterion(outputs, labels)

                val_loss    += loss.item()
                predicted    = outputs.argmax(dim=1)
                val_correct += (predicted == labels).sum().item()

        train_acc  = train_correct / train_size * 100
        val_acc    = val_correct   / val_size   * 100
        current_lr = optimizer.param_groups[0]['lr']

        print(f"Epoch {epoch+1:2d}/{epochs} | "
              f"Train Loss: {train_loss/len(train_loader):.4f} | "
              f"Train Acc: {train_acc:.1f}% | "
              f"Val Acc: {val_acc:.1f}% | "
              f"LR: {current_lr:.6f}")

        scheduler.step(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'results/best_model.pth')
            print(f"  ✅ New best model saved! Val Acc: {val_acc:.1f}%")

    print(f"\nTraining complete! Best Val Accuracy: {best_val_acc:.1f}%")
    return model