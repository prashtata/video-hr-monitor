def get_gt_hr(stft_gt, freqs):
    """
    stft_gt: (B, T, F)
    freqs: (F,)
    returns: (B, T)
    """
    idx = stft_gt.argmax(dim=-1)
    hr = freqs[idx] * 60.0
    return hr