import os
from datetime import datetime
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader, random_split

from data.mnist_dataloader import create_dataloaders


class LinearModel(nn.Module):
    def __init__(self, layer_size):
        super().__init__()

        layers = []
        for i in range(len(layer_size) - 1):
            layers.append(nn.Linear(layer_size[i], layer_size[i + 1]))
            if i < len(layer_size) - 2:
                layers.append(nn.ReLU())

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.model(x)
        x = x.view(x.size(0), 1, 32, 32)
        return x


def sanity_check(test_loader):
    model = LinearModel([32 ** 2, 24 ** 2, 16 ** 2, 32 ** 2])
    model.eval()

    _, noisy_imgs, _ = next(iter(test_loader))

    with torch.no_grad():
        preds = model(noisy_imgs)

    n = 10
    plt.figure(figsize=(2 * n, 6))

    for i in range(n):
        plt.subplot(2, n, i + 1)
        plt.imshow(noisy_imgs[i, 0], vmin=-1, vmax=1)
        plt.title("input")

        plt.subplot(2, n, n + i + 1)
        plt.imshow(preds[i, 0].clamp(-1, 1), vmin=-1, vmax=1)
        plt.title("prediction")

    plt.tight_layout()
    plt.show()


def train_model(
    train_loader,
    val_loader,
    learning_rate,
    num_epochs,
    layer_size,
    model_name,
    checkpoints_dir,
    save_every=10000,
):
    model = LinearModel(layer_size)
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    train_losses = []
    val_losses = []
    iteration = 0

    os.makedirs(checkpoints_dir, exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0

        for clean_imgs, noisy_imgs, _ in train_loader:
            optimizer.zero_grad()
            outputs = model(noisy_imgs)
            loss = criterion(outputs, clean_imgs)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            iteration += 1

            if iteration % save_every == 0:
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "iteration": iteration,
                        "layer_size": layer_size,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                    },
                    os.path.join(checkpoints_dir, f"{model_name}_iter_{iteration}.tar"),
                )

        train_loss = epoch_loss / len(train_loader)
        train_losses.append(train_loss)

        model.eval()
        val_loss_sum = 0.0

        with torch.no_grad():
            for clean_imgs, noisy_imgs, _ in val_loader:
                outputs = model(noisy_imgs)
                val_loss = criterion(outputs, clean_imgs)
                val_loss_sum += val_loss.item()

        val_loss = val_loss_sum / len(val_loader)
        val_losses.append(val_loss)

        print(
            f"{model_name} | Epoch {epoch + 1}/{num_epochs} | "
            f"train loss: {train_loss:.4f} | val loss: {val_loss:.4f}"
        )

    return model, train_losses, val_losses


def compare_trained_and_untrained(trained_model, noisy_imgs, untrained_preds):
    trained_model.eval()

    with torch.no_grad():
        trained_preds = trained_model(noisy_imgs)

    n = 10
    plt.figure(figsize=(2 * n, 6))

    for i in range(n):
        plt.subplot(3, n, i + 1)
        plt.imshow(noisy_imgs[i, 0], cmap="gray", vmin=-1, vmax=1)
        plt.title("input")
        plt.axis("off")

        plt.subplot(3, n, n + i + 1)
        plt.imshow(untrained_preds[i, 0].clamp(-1, 1), cmap="gray", vmin=-1, vmax=1)
        plt.title("untrained")
        plt.axis("off")

        plt.subplot(3, n, 2 * n + i + 1)
        plt.imshow(trained_preds[i, 0].clamp(-1, 1), cmap="gray", vmin=-1, vmax=1)
        plt.title("trained")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


def plot_losses(all_results):
    epochs = range(1, len(next(iter(all_results.values()))["train_losses"]) + 1)

    plt.figure(figsize=(8, 5))
    for model_name, result in all_results.items():
        plt.plot(epochs, result["train_losses"], label=f"{model_name} train")
        plt.plot(epochs, result["val_losses"], "--", label=f"{model_name} val")

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Comparison of Different Layer Sizes")
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load", type=str, default=None)
    args = parser.parse_args()

    base_dir = os.path.dirname(__file__)
    data_loc = os.path.join(base_dir, "data")
    checkpoints_dir = os.path.join(base_dir, "checkpoints")
    results_dir = os.path.join(base_dir, "results")

    batch_size = 64
    learning_rate = 0.01
    num_epochs = 30

    train_loader, test_loader = create_dataloaders(data_loc, batch_size)
    train_dataset = train_loader.dataset

    val_size = int(0.2 * len(train_dataset))
    train_size = len(train_dataset) - val_size
    train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    sanity_check(test_loader)

    trained_models = {}
    all_results = {}

    if args.load is None:
        configs = {
            "layer_1": [32 ** 2, 24 ** 2, 16 ** 2, 32 ** 2],
            "layer_2": [32 ** 2, 28 ** 2, 20 ** 2, 32 ** 2],
        }

        _, noisy_imgs, _ = next(iter(test_loader))

        for model_name, layer_size in configs.items():
            print(f"\nTraining {model_name} with layer size {layer_size}")

            model, train_losses, val_losses = train_model(
                train_loader=train_loader,
                val_loader=val_loader,
                learning_rate=learning_rate,
                num_epochs=num_epochs,
                layer_size=layer_size,
                model_name=model_name,
                checkpoints_dir=checkpoints_dir,
            )

            untrained_model = LinearModel(layer_size)
            untrained_model.eval()

            with torch.no_grad():
                untrained_preds = untrained_model(noisy_imgs)

            trained_models[model_name] = model
            all_results[model_name] = {
                "layer_size": layer_size,
                "model_state_dict": model.state_dict(),
                "train_losses": train_losses,
                "val_losses": val_losses,
                "noisy_imgs": noisy_imgs.clone(),
                "untrained_preds": untrained_preds.clone(),
            }

        save_path = os.path.join(results_dir,"results.tar")
        torch.save({"configs": configs, "all_results": all_results},save_path)
        print(f"Saved results to {save_path}")
    else:
        checkpoint = torch.load(args.load, map_location="cpu")
        configs = checkpoint["configs"]
        all_results = checkpoint["all_results"]

        for model_name, result in all_results.items():
            model = LinearModel(result["layer_size"])
            model.load_state_dict(result["model_state_dict"])
            trained_models[model_name] = model

        print(f"Loaded results from {args.load}")

    plot_losses(all_results)

    for model_name, model in trained_models.items():
        print(f"\nComparing predictions for {model_name}")
        compare_trained_and_untrained(
            model,
            all_results[model_name]["noisy_imgs"],
            all_results[model_name]["untrained_preds"],
        )


if __name__ == "__main__":
    main()
