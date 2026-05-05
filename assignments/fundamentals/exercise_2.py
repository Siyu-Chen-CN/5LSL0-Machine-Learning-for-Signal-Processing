import os
from datetime import datetime
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader, random_split

from data.mnist_dataloader import create_dataloaders


class NoiseDetectionNet(nn.Module):
    def __init__(self, hidden_sizes):
        super().__init__()

        layer_sizes = [32 * 32] + hidden_sizes + [1]
        layers = []

        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            if i < len(layer_sizes) - 2:
                layers.append(nn.ReLU())

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.network(x).squeeze(1)


def make_classification_batch(clean_imgs, noisy_imgs):
    inputs = torch.cat([clean_imgs, noisy_imgs], dim=0)
    targets = torch.cat(
        [
            torch.zeros(clean_imgs.size(0), device=clean_imgs.device),
            torch.ones(noisy_imgs.size(0), device=noisy_imgs.device),
        ],
        dim=0,
    )
    return inputs, targets


def evaluate(model, data_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for clean_imgs, noisy_imgs, _ in data_loader:
            clean_imgs = clean_imgs.to(device)
            noisy_imgs = noisy_imgs.to(device)

            inputs, targets = make_classification_batch(clean_imgs, noisy_imgs)
            logits = model(inputs)
            loss = criterion(logits, targets)

            predictions = (torch.sigmoid(logits) >= 0.5).float()

            total_loss += loss.item() * targets.size(0)
            total_correct += (predictions == targets).sum().item()
            total_samples += targets.size(0)

    avg_loss = total_loss / total_samples
    accuracy = 100 * total_correct / total_samples
    return avg_loss, accuracy


def train_model(train_loader, val_loader, hidden_sizes, learning_rate, num_epochs, device):
    model = NoiseDetectionNet(hidden_sizes).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_losses = []
    val_losses = []
    val_acc_before = []
    val_acc_after = []

    for epoch in range(num_epochs):
        _, acc_before = evaluate(model, val_loader, criterion, device)
        val_acc_before.append(acc_before)

        model.train()
        total_train_loss = 0.0
        total_train_samples = 0

        for clean_imgs, noisy_imgs, _ in train_loader:
            clean_imgs = clean_imgs.to(device)
            noisy_imgs = noisy_imgs.to(device)

            inputs, targets = make_classification_batch(clean_imgs, noisy_imgs)

            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * targets.size(0)
            total_train_samples += targets.size(0)

        train_loss = total_train_loss / total_train_samples
        val_loss, acc_after = evaluate(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_acc_after.append(acc_after)

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"train loss: {train_loss:.4f} | "
            f"val loss: {val_loss:.4f} | "
            f"val acc before: {acc_before:.2f}% | "
            f"val acc after: {acc_after:.2f}%"
        )

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_acc_before": val_acc_before,
        "val_acc_after": val_acc_after,
    }


def plot_results(results):
    epochs = range(1, len(next(iter(results.values()))["train_losses"]) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    for model_name, history in results.items():
        plt.plot(epochs, history["train_losses"], label=f"{model_name} train")
        plt.plot(epochs, history["val_losses"], "--", label=f"{model_name} val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train and Validation Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    for model_name, history in results.items():
        plt.plot(epochs, history["val_acc_before"], ":", label=f"{model_name} before")
        plt.plot(epochs, history["val_acc_after"], label=f"{model_name} after")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy (%)")
    plt.title("Validation Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--load",
        type=str,
        default=None,
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_dir = os.path.dirname(__file__)
    results_dir = os.path.join(base_dir, "results_2")

    if args.load is not None:
        checkpoint = torch.load(args.load, map_location="cpu")
        results = checkpoint["results"]
        print(f"Loaded results from {args.load}")
        plot_results(results)
        return

    data_loc = os.path.join(base_dir, "data")
    batch_size = 64
    learning_rate = 1e-3
    num_epochs = 20

    train_loader, _ = create_dataloaders(data_loc, batch_size)
    train_dataset = train_loader.dataset

    val_size = int(0.2 * len(train_dataset))
    train_size = len(train_dataset) - val_size
    train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    configs = {"model_1": [128], "model_2": [256, 64]}
    results = {}

    for model_name, hidden_sizes in configs.items():
        print(f"\nTraining {model_name} with hidden sizes {hidden_sizes}")
        results[model_name] = train_model(
            train_loader=train_loader,
            val_loader=val_loader,
            hidden_sizes=hidden_sizes,
            learning_rate=learning_rate,
            num_epochs=num_epochs,
            device=device,
        )

    save_path = os.path.join(results_dir, "results_2.tar")
    torch.save({"configs": configs, "results": results}, save_path)
    print(f"Saved results to {save_path}")

    plot_results(results)


if __name__ == "__main__":
    main()
