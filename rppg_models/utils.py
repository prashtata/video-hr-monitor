def compute_hr(p, freqs):
    """
    p: (B, T, F)
    freqs: (F,)
    returns: (B, T) in BPM
    """
    hr = (p * freqs.view(1, 1, -1)).sum(dim=-1)
    return hr * 60.0