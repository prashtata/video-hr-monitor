import torch


class STFTProcessor:
    def __init__(self, fs=30, n_fft=256, hop_length=32, win_length=256):
        self.fs = fs
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length

        # Hann window (important)
        self.window = torch.hann_window(win_length)

        # Frequency axis
        self.freqs = torch.fft.rfftfreq(n_fft, d=1.0 / fs)

        # Physiological band (Hz)
        self.f_min = 0.7
        self.f_max = 3.0

        # Mask indices
        self.freq_mask = (self.freqs >= self.f_min) & (self.freqs <= self.f_max)

        # Precompute masked freqs
        self.freqs_masked = self.freqs[self.freq_mask]

    def compute_stft(self, signal):
        """
        signal: (B, T) or (T,)
        returns: (B, T_frames, F_masked)
        """

        if signal.dim() == 1:
            signal = signal.unsqueeze(0)

        # Normalize (CRITICAL)
        signal = (signal - signal.mean(dim=-1, keepdim=True)) / (
            signal.std(dim=-1, keepdim=True) + 1e-6
        )

        # Compute STFT
        stft = torch.stft(
            signal,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(signal.device),
            return_complex=True,
        )

        # stft shape: (B, F, T_frames)
        stft = stft.permute(0, 2, 1)  # → (B, T_frames, F)

        # Magnitude
        mag = torch.abs(stft)

        # Apply frequency mask
        mag = mag[:, :, self.freq_mask]

        return mag

    def get_freqs(self):
        return self.freqs_masked

    def freq_to_bpm(self, freqs):
        return freqs * 60.0
    
    
    
# if __name__ == "__main__":
#     import matplotlib.pyplot as plt
#     import numpy as np

#     fs = 30
#     t = np.linspace(0, 10, fs * 10)

#     # Simulated HR = 1.2 Hz (72 BPM)
#     signal = np.sin(2 * np.pi * 1.2 * t)

#     signal = torch.tensor(signal, dtype=torch.float32)

#     stft_proc = STFTProcessor(fs=fs)

#     spec = stft_proc.compute_stft(signal)
#     freqs = stft_proc.get_freqs().numpy()

#     plt.imshow(spec[0].T, aspect='auto', origin='lower',
#             extent=[0, spec.shape[1], freqs[0], freqs[-1]])

#     plt.ylabel("Frequency (Hz)")
#     plt.xlabel("Time Frame")
#     plt.title("Spectrogram (Hz)")
#     plt.colorbar()
#     plt.show()