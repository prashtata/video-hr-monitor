import torch
import torch.nn as nn


class STFTModel(nn.Module):
    def __init__(self, n_freq):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=1)
        )

    def forward(self, x):
        """
        x: (B, 1, T, F)
        returns:
            p: (B, T, F)
        """
        logits = self.net(x).squeeze(1)  # (B, T, F)
        p = torch.softmax(logits, dim=-1)
        return p