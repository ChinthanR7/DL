# api/train.py
from fastapi import FastAPI, Query
from pydantic import BaseModel
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

app = FastAPI()

device = torch.device("cpu")  # Vercel serverless: CPU-only

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)

class SimpleFFN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, activation="relu", leaky_slope=0.01):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.activation = activation.lower()
        self.leaky_slope = leaky_slope

        if self.activation == "leakyrelu":
            self.act = nn.LeakyReLU(negative_slope=self.leaky_slope)
        elif self.activation == "elu":
            self.act = nn.ELU()
        else:
            self.act = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x

def prepare_data(test_size=0.2, val_size=0.2, random_state=42):
    digits = load_digits()
    X = digits.data.astype(np.float32)
    y = digits.target.astype(np.int64)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_size, random_state=random_state, stratify=y_train_val
    )
    return (torch.from_numpy(X_train), torch.from_numpy(y_train)), \
           (torch.from_numpy(X_val), torch.from_numpy(y_val)), \
           (torch.from_numpy(X_test), torch.from_numpy(y_test))

def dataset_to_loader(X, y, batch_size=64, shuffle=True):
    ds = TensorDataset(X, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

def train_model(model, train_loader, val_loader, epochs=5, lr=1e-3, weight_decay=0.0):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)
        epoch_train_loss = running_loss / len(train_loader.dataset)
        history["train_loss"].append(epoch_train_loss)

        # Validation
        model.eval()
        val_loss = 0.0
        preds = []
        labs = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss += loss.item() * xb.size(0)
                preds.append(torch.argmax(logits, dim=1).cpu().numpy())
                labs.append(yb.cpu().numpy())
        epoch_val_loss = val_loss / len(val_loader.dataset)
        preds = np.concatenate(preds)
        labs = np.concatenate(labs)
        val_acc = float(accuracy_score(labs, preds))
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(val_acc)

    return model, history

def evaluate_model(model, test_loader):
    model.eval()
    preds = []
    labs = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            logits = model(xb)
            preds.append(torch.argmax(logits, dim=1).cpu().numpy())
            labs.append(yb.numpy())
    preds = np.concatenate(preds)
    labs = np.concatenate(labs)
    acc = float(accuracy_score(labs, preds))
    cm = confusion_matrix(labs, preds).tolist()
    return acc, cm

@app.get("/api/train")
def train_endpoint(
    activation: str = Query("ReLU", regex="^(ReLU|LeakyReLU|ELU)$"),
    epochs: int = Query(5, ge=1, le=50),
    hidden_dim: int = Query(64, ge=8, le=512),
    batch_size: int = Query(64, ge=8, le=256),
    lr: float = Query(1e-3, gt=0.0),
    leaky_slope: float = Query(0.01, ge=0.001, le=0.5)
):
    """Train a tiny model and return metrics. Keep epochs small to avoid timeout."""
    set_seed(42)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = prepare_data()
    train_loader = dataset_to_loader(X_train, y_train, batch_size=batch_size, shuffle=True)
    val_loader = dataset_to_loader(X_val, y_val, batch_size=batch_size, shuffle=False)
    test_loader = dataset_to_loader(X_test, y_test, batch_size=batch_size, shuffle=False)

    model = SimpleFFN(input_dim=X_train.shape[1], hidden_dim=hidden_dim, output_dim=len(torch.unique(y_train)), activation=activation, leaky_slope=leaky_slope)

    start = time.time()
    model, history = train_model(model, train_loader, val_loader, epochs=epochs, lr=lr)
    duration = time.time() - start
    test_acc, cm = evaluate_model(model, test_loader)

    return {
        "activation": activation,
        "epochs": epochs,
        "hidden_dim": hidden_dim,
        "batch_size": batch_size,
        "lr": lr,
        "leaky_slope": leaky_slope,
        "test_accuracy": test_acc,
        "confusion_matrix": cm,
        "duration_s": duration,
        "history": history
    }
