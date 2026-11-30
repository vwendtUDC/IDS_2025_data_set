import sys, joblib, torch
import numpy as np
from torch.utils.data import DataLoader
from dataset import load_and_clean_df, IDSSequenceDataset
from model import ReLUMLP

def predict_probabilities(data_path: str, checkpoint_path: str = "checkpoints/relu_mlp.pt") -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    scaler = joblib.load("checkpoints/scaler.joblib")
    cfg = ckpt["config"]
    df = load_and_clean_df(data_path, cfg["data"]["target_col"])
    X_scaled = scaler.transform(df[ckpt["feature_cols"]].values.astype(np.float32))
    seq_ds = IDSSequenceDataset(X_scaled, None, cfg["data"]["window_size"], cfg["data"]["stride"])
    loader = DataLoader(seq_ds, batch_size=512, shuffle=False)
    model = ReLUMLP(ckpt["input_dim"], cfg["model"]["hidden_dims"], len(cfg["classes"]), dropout=0.0).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    all_probs = [model.predict_proba(bx.to(device)).cpu().numpy() for bx in loader]
    return np.vstack(all_probs)

if __name__ == "__main__":
    input_file = sys.argv[1] if len(sys.argv) > 1 else "data/IDS25short_bCLbws.xlsx"
    probs = predict_probabilities(input_file)
    print(f"Generated {probs.shape[0]} probability vectors of shape {probs.shape}:")
    print(np.round(probs[:5], 4))
