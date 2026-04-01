import os
import torch
from torch.utils.data import Dataset
import cv2
import numpy as np

from .preprocess import FaceProcessor, chrom_from_patches


class RPPGDataset(Dataset):
    def __init__(self, video_paths, bvp_paths, cache_dir="cache"):
        self.video_paths = video_paths
        self.bvp_paths = bvp_paths
        self.processor = FaceProcessor()

        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

        self._prepare_cache()

    def __len__(self):
        return len(self.video_paths)

    def _cache_path(self, video_path):
        subject = os.path.basename(os.path.dirname(video_path))
        return os.path.join(self.cache_dir, subject + ".npz")

    def _process_video(self, video_path):
        cap = cv2.VideoCapture(video_path)

        signal = []
        last_face = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            face = self.processor.detect_face(frame)

            # fallback if detection fails
            if face is None:
                face = last_face
            else:
                last_face = face

            if face is None:
                continue

            patches = self.processor.extract_rois(frame, face)

            if len(patches) == 0:
                continue

            value = chrom_from_patches(patches)
            signal.append(value)

        cap.release()

        return np.array(signal)

    def _resample_signal(self, signal, target_len):
        x_old = np.linspace(0, 1, len(signal))
        x_new = np.linspace(0, 1, target_len)
        return np.interp(x_new, x_old, signal)

    def _prepare_cache(self):
        print("Preparing cache...")

        for video_path, bvp_path in zip(self.video_paths, self.bvp_paths):
            cache_path = self._cache_path(video_path)

            if os.path.exists(cache_path):
                continue

            signal = self._process_video(video_path)
            signal_len = len(signal)

            gt_data = np.loadtxt(bvp_path)
            gt_bvp = gt_data[0] if gt_data.ndim == 2 else gt_data

            gt_bvp = self._resample_signal(gt_bvp, signal_len)

            np.savez(
                cache_path,
                signal=signal,
                gt_bvp=gt_bvp
            )

        print("Cache ready.")

    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        cache_path = self._cache_path(video_path)

        data = np.load(cache_path)
        signal = data["signal"]
        gt_bvp = data["gt_bvp"]

        return (
            torch.tensor(signal, dtype=torch.float32),
            torch.tensor(gt_bvp, dtype=torch.float32),
        )