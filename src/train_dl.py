import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

torch.manual_seed(42)
np.random.seed(42)


class GNSSCNN(nn.Module):

    def __init__(self, channels, classes):

        super().__init__()

        self.network = nn.Sequential(
            nn.Conv1d(channels, 32, 5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Conv1d(32, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, classes)
        )

    def forward(self, x):
        return self.network(x)


def train():

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print("Training device:", device)

    X = np.load(
        DATA / "dl_sequences.npy"
    ).astype(np.float32)

    df = pd.read_csv(DATA / "window_metadata.csv")
    splits = np.load(DATA / "split_indices.npz")

    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]

    assert len(X) == len(df)
    assert np.array_equal(
        df["window_id"].to_numpy(),
        splits["window_ids"]
    ), "Window order mismatch"

    encoder = LabelEncoder()
    y = encoder.fit_transform(df["label"])

    # Train-only channel normalisation
    mean = X[train_idx].mean(axis=(0, 1))
    std = X[train_idx].std(axis=(0, 1))
    std = np.where(std < 1e-8, 1.0, std)

    X = (X - mean) / std

    # Convert N,T,C into N,C,T for Conv1D
    X = np.transpose(X, (0, 2, 1)).copy()

    def loader(indices, shuffle=False):

        dataset = TensorDataset(
            torch.from_numpy(X[indices]),
            torch.tensor(
                y[indices],
                dtype=torch.long
            )
        )

        return DataLoader(
            dataset,
            batch_size=32,
            shuffle=shuffle
        )

    train_loader = loader(train_idx, True)
    val_loader = loader(val_idx)
    test_loader = loader(test_idx)

    model = GNSSCNN(
        X.shape[1],
        len(encoder.classes_)
    ).to(device)

    counts = np.bincount(
        y[train_idx],
        minlength=len(encoder.classes_)
    )

    weights = len(train_idx) / (
        len(counts) * counts
    )

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(
            weights,
            dtype=torch.float32,
            device=device
        )
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001
    )

    def evaluate(data_loader):

        model.eval()

        actual = []
        predicted = []
        total_loss = 0

        with torch.no_grad():

            for xb, yb in data_loader:

                xb = xb.to(device)
                yb = yb.to(device)

                output = model(xb)

                loss = criterion(output, yb)

                total_loss += loss.item() * len(yb)

                predicted.extend(
                    output.argmax(1).cpu().numpy()
                )

                actual.extend(yb.cpu().numpy())

        return (
            np.array(actual),
            np.array(predicted),
            total_loss / len(data_loader.dataset)
        )

    best_f1 = -1
    best_state = None
    patience = 8
    waiting = 0
    history = []

    for epoch in range(1, 41):

        model.train()
        total_loss = 0

        for xb, yb in train_loader:

            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()

            output = model(xb)
            loss = criterion(output, yb)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(yb)

        train_loss = total_loss / len(train_idx)

        actual, predicted, val_loss = evaluate(
            val_loader
        )

        val_f1 = f1_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": val_f1
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Train loss {train_loss:.4f} | "
            f"Val loss {val_loss:.4f} | "
            f"Val F1 {val_f1:.4f}"
        )

        if val_f1 > best_f1:

            best_f1 = val_f1
            best_state = copy.deepcopy(
                model.state_dict()
            )

            waiting = 0

        else:
            waiting += 1

        if waiting >= patience:
            print("Early stopping triggered.")
            break

    model.load_state_dict(best_state)

    actual, predicted, test_loss = evaluate(
        test_loader
    )

    results = {
        "model": "1d_cnn",
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                actual, predicted
            )
        ),
        "macro_f1": float(
            f1_score(
                actual, predicted,
                average="macro"
            )
        ),
        "validation_macro_f1": float(best_f1)
    }

    print("\nCNN Test Results:")
    print(results)

    print(classification_report(
        actual,
        predicted,
        labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_,
        zero_division=0
    ))

    torch.save({
        "model_state_dict": {
            k: v.cpu()
            for k, v in model.state_dict().items()
        },
        "channels": X.shape[1],
        "classes": encoder.classes_.tolist(),
        "mean": mean.tolist(),
        "std": std.tolist()
    }, MODELS / "gnss_cnn.pt")

    pd.DataFrame(history).to_csv(
        REPORTS / "dl_training_history.csv",
        index=False
    )

    pd.DataFrame(
        confusion_matrix(
            actual, predicted,
            labels=np.arange(len(encoder.classes_))
        ),
        index=encoder.classes_,
        columns=encoder.classes_
    ).to_csv(
        REPORTS / "dl_confusion_matrix.csv"
    )

    with open(
        REPORTS / "dl_test_results.json", "w"
    ) as f:
        json.dump(results, f, indent=4)

    pd.DataFrame({
        "window_id": df.iloc[test_idx]["window_id"],
        "group_id": df.iloc[test_idx]["group_id"],
        "actual": encoder.inverse_transform(actual),
        "predicted": encoder.inverse_transform(predicted)
    }).to_csv(
        REPORTS / "dl_predictions.csv",
        index=False
    )

    print("\nDeep learning training completed.")


if __name__ == "__main__":
    train()
