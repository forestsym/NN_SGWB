"""Shared utilities for the population workflow."""
import numpy as np


def infer_full_frame(model, raw, whitening, args, device):
    import torch
    from denoiser_model import robust_rms
    xw = whitening.transform_np(raw)
    scale = robust_rms(xw, axis=-1, keepdims=True, eps=1e-6)
    normalized = xw / scale
    xin = torch.from_numpy(normalized[None]).to(device).float()
    with torch.inference_mode():
        output = model(xin).cpu().numpy()[0]
    if output.shape != raw.shape or not np.isfinite(output).all():
        raise ValueError('Invalid full-frame model output')
    target = args['prediction_target']
    if target in ('signal', 'partial_signal'):
        restored = output / float(args['target_gain'])
    elif target == 'partial_clean':
        alpha = float(args['residual_noise_alpha'])
        restored = alpha * normalized + (1 - alpha) * output / float(args['clean_target_gain'])
    elif target == 'noise_subtract':
        restored = normalized - output
    else:
        raise ValueError(f'Unsupported prediction_target: {target}')
    result = whitening.inverse_np(restored * scale).astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite restored model output')
    return result
