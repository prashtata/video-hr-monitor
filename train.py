import os
import glob
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import matplotlib.pyplot as plt

from data.dataset import RPPGDataset
from rppg_signal.stft import STFTProcessor

from rppg_models.stft_model import STFTModel
from rppg_models.loss import gaussian_target, compute_loss
from rppg_models.utils import compute_hr


# Config
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 4
EPOCHS = 20
LR = 1e-3

PATIENCE = 5
EMA_ALPHA = 0.3

CHECKPOINT_PATH = "temp_best_model.pt"
FINAL_MODEL_PATH = "best_model.pt"

UBFC_ROOT = "/run/media/daevinci/Data/Datasets/UBFC/DATASET_2"


# Collate function
def collate_fn_clip(batch):
    signals, gts = zip(*batch)

    lengths = [len(s) for s in signals]
    min_len = min(lengths)

    clipped_signals = []
    clipped_gts = []

    for s, g in zip(signals, gts):
        if len(s) == min_len:
            start = 0
        else:
            start = torch.randint(0, len(s) - min_len, (1,)).item()

        clipped_signals.append(s[start:start + min_len])
        clipped_gts.append(g[start:start + min_len])

    return (
        torch.stack(clipped_signals),
        torch.stack(clipped_gts),
    )


# Dataset loading
def extract_subject_id(path):
    name = os.path.basename(os.path.dirname(path))
    return int(''.join(filter(str.isdigit, name)))


videos = glob.glob(os.path.join(UBFC_ROOT, "*", "*.avi"))
videos = sorted(videos, key=extract_subject_id)

bvp_paths = [
    os.path.join(os.path.dirname(v), "ground_truth.txt")
    for v in videos
]

dataset = RPPGDataset(videos, bvp_paths)

# Split (80/20)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn_clip,
    drop_last=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn_clip,
    drop_last=True
)


# Model + STFT
stft_proc = STFTProcessor(fs=30)
freqs = stft_proc.get_freqs().to(DEVICE)

model = STFTModel(n_freq=len(freqs)).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR)


# Metrics
def mae(pred, gt):
    return torch.mean(torch.abs(pred - gt))


# Training setup
train_losses = []
train_mae_list = []
test_mae_list = []

best_test_mae = float("inf")
best_ema_mae = float("inf")
epochs_no_improve = 0
ema_mae = None


# Training loop
for epoch in range(EPOCHS):
    model.train()

    total_loss = 0
    total_mae = 0

    for signal, gt in tqdm(train_loader, desc=f"Epoch {epoch+1}"):

        signal = signal.to(DEVICE)
        gt = gt.to(DEVICE)

        # STFT
        spec_input = stft_proc.compute_stft(signal).to(DEVICE)
        spec_gt = stft_proc.compute_stft(gt).to(DEVICE)

        x = spec_input.unsqueeze(1)  # (B,1,T,F)

        # Forward
        p = model(x)

        # GT frequency
        gt_idx = spec_gt.argmax(dim=-1)
        gt_freq = freqs[gt_idx]

        target = gaussian_target(freqs, gt_freq)

        # HR
        hr_pred = compute_hr(p, freqs)
        hr_gt = gt_freq * 60.0

        # Loss
        loss = compute_loss(p, target, hr_pred)

        # Backprop
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        total_mae += mae(hr_pred, hr_gt).item()

    avg_loss = total_loss / len(train_loader)
    avg_mae = total_mae / len(train_loader)

    train_losses.append(avg_loss)
    train_mae_list.append(avg_mae)

    # Evaluation
    model.eval()
    test_mae = 0

    with torch.no_grad():
        for signal, gt in test_loader:
            signal = signal.to(DEVICE)
            gt = gt.to(DEVICE)

            spec_input = stft_proc.compute_stft(signal).to(DEVICE)
            spec_gt = stft_proc.compute_stft(gt).to(DEVICE)

            x = spec_input.unsqueeze(1)

            p = model(x)

            gt_idx = spec_gt.argmax(dim=-1)
            gt_freq = freqs[gt_idx]

            hr_pred = compute_hr(p, freqs)
            hr_gt = gt_freq * 60.0

            test_mae += mae(hr_pred, hr_gt).item()

    test_mae /= len(test_loader)
    test_mae_list.append(test_mae)

    print(f"\nEpoch {epoch+1}")
    print(f"Train Loss: {avg_loss:.4f}")
    print(f"Train MAE (BPM): {avg_mae:.2f}")
    print(f"Test MAE (BPM): {test_mae:.2f}")

    # EMA smoothing
    if ema_mae is None:
        ema_mae = test_mae
    else:
        ema_mae = EMA_ALPHA * test_mae + (1 - EMA_ALPHA) * ema_mae

    print(f"EMA Test MAE: {ema_mae:.2f}")

    # Save best model (RAW MAE)
    if test_mae < best_test_mae:
        best_test_mae = test_mae
        torch.save(model.state_dict(), CHECKPOINT_PATH)
        print("✅ New best model saved")

    # Early stopping (EMA trend)
    if ema_mae < best_ema_mae:
        best_ema_mae = ema_mae
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
        print(f"EMA not improving for {epochs_no_improve} epochs")

    if epochs_no_improve >= PATIENCE:
        print("Early stopping triggered (EMA plateau)")
        break


# Final model handling
if os.path.exists(CHECKPOINT_PATH):
    model.load_state_dict(torch.load(CHECKPOINT_PATH))
    torch.save(model.state_dict(), FINAL_MODEL_PATH)
    os.remove(CHECKPOINT_PATH)

    print(f"Best model saved to {FINAL_MODEL_PATH}")
else:
    print("No checkpoint found")


# Plot results
plt.figure()
plt.plot(train_losses, label="Train Loss")
plt.title("Training Loss")
plt.legend()
plt.show()

plt.figure()
plt.plot(train_mae_list, label="Train MAE")
plt.plot(test_mae_list, label="Test MAE")
plt.title("HR Estimation MAE (BPM)")
plt.legend()
plt.show()