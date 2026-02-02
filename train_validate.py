import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from model import LSTMAttention

# ---------------- CONFIG ----------------
WINDOW = 24
HORIZON = 6
HIDDEN_LIST = [16, 32]
LR_LIST = [1e-3, 5e-4]
EPOCHS = 5
# ----------------------------------------

# Load data
df = pd.read_csv("data.csv")

# Scale features (not target)
scaler = StandardScaler()
df[df.columns[:-1]] = scaler.fit_transform(df[df.columns[:-1]])

# -------- Sliding window creation --------
X, y = [], []
values = df.values

for i in range(len(df) - WINDOW - HORIZON):
    X.append(values[i:i+WINDOW, :-1])
    y.append(values[i+WINDOW:i+WINDOW+HORIZON, -1])

X = torch.tensor(np.array(X), dtype=torch.float32)
y = torch.tensor(np.array(y), dtype=torch.float32)

# -------- Train / Val / Test split --------
n = len(X)
train_end = int(0.7 * n)
val_end   = int(0.85 * n)

Xtr, Xva, Xte = X[:train_end], X[train_end:val_end], X[val_end:]
ytr, yva, yte = y[:train_end], y[train_end:val_end], y[val_end:]

# -------- Hyperparameter search --------
best_rmse = float("inf")
best_model = None

for hidden in HIDDEN_LIST:
    for lr in LR_LIST:
        model = LSTMAttention(X.size(-1), hidden, HORIZON)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = torch.nn.MSELoss()

        # Training
        for _ in range(EPOCHS):
            optimizer.zero_grad()
            pred, _ = model(Xtr)
            loss = loss_fn(pred, ytr)
            loss.backward()
            optimizer.step()

        # Validation
        with torch.no_grad():
            val_pred, _ = model(Xva)

        val_pred_f = val_pred.flatten()
        yva_f = yva.flatten()

        val_rmse = mean_squared_error(yva_f, val_pred_f) ** 0.5
        val_mae  = mean_absolute_error(yva_f, val_pred_f)

        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_model = model

# -------- Final Test Evaluation --------
with torch.no_grad():
    test_pred, attention = best_model(Xte)

test_pred_f = test_pred.flatten()
yte_f = yte.flatten()

rmse = mean_squared_error(yte_f, test_pred_f) ** 0.5
mae  = mean_absolute_error(yte_f, test_pred_f)
mape = (np.abs((yte_f - test_pred_f) / yte_f)).mean().item() * 100

# Save attention weights
np.save("attention.npy", attention.numpy())

# Save results table
with open("results_table.txt", "w") as f:
    f.write("Model,RMSE,MAE,MAPE\n")
    f.write(f"RNN_Attention,{rmse:.4f},{mae:.4f},{mape:.2f}")

print("TEST RESULTS")
print("RMSE:", rmse)
print("MAE :", mae)
print("MAPE:", mape)
