import torch
import numpy as np
import cv2
import time

from rppg_signal.stft import STFTProcessor
from rppg_models.stft_model import STFTModel
from rppg_models.utils import compute_hr

from data.preprocess import FaceProcessor, chrom_from_patches


class RPPGInference:
    def __init__(self, model_path, device="cpu"):
        self.device = device

        self.stft = STFTProcessor(fs=30)
        self.freqs = self.stft.get_freqs().to(device)

        self.model = STFTModel(len(self.freqs)).to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.eval()

        self.face_proc = FaceProcessor()

        self.min_signal_len = 128

    def extract_signal_from_frames(self, frames, progress_callback=None):
        signal = []
        last_face = None

        total = len(frames)

        for i, frame in enumerate(frames):
            if progress_callback:
                progress_callback(i / total)

            face = self.face_proc.detect_face(frame)

            if face is None:
                face = last_face
            else:
                last_face = face

            if face is None:
                continue

            patches = self.face_proc.extract_rois(frame, face)
            if len(patches) == 0:
                continue

            val = chrom_from_patches(patches)

            if np.isnan(val) or np.isinf(val):
                continue

            signal.append(val)

        if len(signal) == 0:
            return None

        signal = np.array(signal, dtype=np.float32)
        signal = signal[~np.isnan(signal)]
        signal = signal[~np.isinf(signal)]

        if len(signal) == 0:
            return None

        return signal

    def extract_signal_from_video(self, video_path, progress_callback=None):
        cap = cv2.VideoCapture(video_path)

        frames = []
        start_time = time.time()

        MAX_DURATION = 30  # seconds
        MAX_FRAMES = 900   # ~30s @ 30fps

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frames.append(frame)

            # Safeguards
            if len(frames) >= MAX_FRAMES:
                break

            if time.time() - start_time > MAX_DURATION:
                break

        cap.release()

        if len(frames) == 0:
            return None

        return self.extract_signal_from_frames(frames, progress_callback)

    def predict_hr(self, signal):
        if signal is None:
            return None

        signal = np.asarray(signal)

        if signal.ndim != 1 or len(signal) < self.min_signal_len:
            return None

        if np.isnan(signal).any() or np.isinf(signal).any():
            return None

        signal = torch.tensor(signal, dtype=torch.float32)
        signal = (signal - signal.mean()) / (signal.std() + 1e-6)
        signal = signal.unsqueeze(0).to(self.device)

        try:
            spec = self.stft.compute_stft(signal).to(self.device)
        except Exception:
            return None

        if spec is None or spec.shape[1] < 2:
            return None

        x = spec.unsqueeze(1)

        with torch.no_grad():
            p = self.model(x)

        if torch.isnan(p).any():
            return None

        hr = compute_hr(p, self.freqs)
        hr = hr.squeeze().cpu().numpy()

        if len(hr) == 0 or np.isnan(hr).any():
            return None

        return hr