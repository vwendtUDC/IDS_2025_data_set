import os, yaml, joblib, torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import load_and_clean_df, prepare_datasets
from model import ReLUMLP

def main():
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = load_and_clean_df(cfg["data"]["path"], cfg["data"]["target_col"])
    train_ds, val_ds, scaler, feature_cols = prepare_datasets(
        df, cfg["data"]["target_col"], cfg["classes"],
        cfg["data"]["window_size"], cfg["data"]["stride"], cfg["data"]["test_size"]
    )
    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"], shuffle=False)
    input_dim = cfg["data"]["window_size"] * len(feature_cols)
    model = ReLUMLP(input_dim, cfg["model"]["hidden_dims"], len(cfg["classes"]), cfg["model"]["dropout"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["training"]["learning_rate"])
    os.makedirs(os.path.dirname(cfg["training"]["checkpoint_path"]), exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(by)
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                val_loss += criterion(logits, by).item() * len(by)
                correct += (logits.argmax(dim=-1) == by).sum().item()
                total += len(by)
        train_loss /= len(train_ds)
        val_loss /= len(val_ds)
        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {correct / max(total, 1):.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"model_state_dict": model.state_dict(), "input_dim": input_dim, "feature_cols": feature_cols, "config": cfg}, cfg["training"]["checkpoint_path"])
            joblib.dump(scaler, "checkpoints/scaler.joblib")

if __name__ == "__main__":
    main()
