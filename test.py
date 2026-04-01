from data.dataset import RPPGDataset
from rppg_signal.stft import STFTProcessor

from rppg_models.stft_model import STFTModel
from rppg_models.loss import gaussian_target
from rppg_models.utils import compute_hr

import torch
import matplotlib.pyplot as plt


if __name__ == "__main__":
    import glob
    import os
    from tqdm import tqdm

    def extract_subject_id(path):
        name = os.path.basename(os.path.dirname(path))
        return int(''.join(filter(str.isdigit, name)))

    UBFC_ROOT = "/run/media/daevinci/Data/Datasets/UBFC/DATASET_2"

    videos = glob.glob(os.path.join(UBFC_ROOT, "*", "*.avi"))
    videos = sorted(videos, key=extract_subject_id)
    videos = videos[:1]

    for vid in tqdm(videos, desc="Processing UBFC"):
        video_path = vid
        subject_dir = os.path.dirname(vid)
        bvp_path = os.path.join(subject_dir, "ground_truth.txt")

    # Load dataset
    dataset = RPPGDataset([video_path], [bvp_path])
    signal, gt = dataset[0]

    print("Signal shape:", signal.shape)
    print("GT shape:", gt.shape)

    # STFT
    stft_proc = STFTProcessor(fs=30)

    signal = signal.unsqueeze(0)  # (1, T)
    gt = gt.unsqueeze(0)

    spec_input = stft_proc.compute_stft(signal)   # (1, T, F)
    spec_gt = stft_proc.compute_stft(gt)

    freqs = stft_proc.get_freqs()

    print("STFT input shape:", spec_input.shape)
    print("STFT GT shape:", spec_gt.shape)

    # Model
    model = STFTModel(n_freq=len(freqs))

    x = spec_input.unsqueeze(1)  # (B, 1, T, F)

    with torch.no_grad():
        p = model(x)

    print("Model output shape:", p.shape)

    # HR prediction
    hr_pred = compute_hr(p, freqs)

    print("HR shape:", hr_pred.shape)
    print("HR sample:", hr_pred[0, :10])

    # GT HR
    gt_idx = spec_gt.argmax(dim=-1)
    hr_gt = freqs[gt_idx] * 60.0

    # Build target distribution
    target = gaussian_target(freqs, freqs[gt_idx])

    print("Target shape:", target.shape)

    # Plot HR comparison
    plt.figure()
    plt.plot(hr_pred[0].numpy(), label="Predicted HR")
    plt.plot(hr_gt[0].numpy(), label="GT HR")
    plt.legend()
    plt.title("HR Comparison")
    plt.show()

    # Plot spectrogram (input)
    plt.figure()
    plt.imshow(spec_input[0].T, aspect='auto', origin='lower',
               extent=[0, spec_input.shape[1], freqs[0], freqs[-1]])
    plt.title("Input Spectrogram")
    plt.ylabel("Hz")
    plt.xlabel("Time")
    plt.colorbar()
    plt.show()

    # Plot predicted distribution
    plt.figure()
    plt.imshow(p[0].T.numpy(), aspect='auto', origin='lower',
               extent=[0, p.shape[1], freqs[0], freqs[-1]])
    plt.title("Predicted Frequency Distribution")
    plt.ylabel("Hz")
    plt.xlabel("Time")
    plt.colorbar()
    plt.show()