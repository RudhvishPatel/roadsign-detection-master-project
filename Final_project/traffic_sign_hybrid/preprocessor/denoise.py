# traffic_sign_hybrid/preprocessor/denoise.py

import cv2
import numpy as np

def denoise_classical(image: np.ndarray) -> np.ndarray:
    """
    Apply classical denoising filters (e.g. bilateral filter)
    which help remove noise while preserving edges.
    """
    # Bilateral filter parameters (customize as needed)
    d = 9
    sigma_color = 75
    sigma_space = 75
    denoised = cv2.bilateralFilter(image, d, sigma_color, sigma_space)
    return denoised

def denoise_with_model(image: np.ndarray, model=None) -> np.ndarray:
    """
    Placeholder for a pretrained denoising model (e.g. 4KDehazing).
    If you have a PyTorch or TensorFlow denoiser, load it and pass it here.
    Currently returns input unchanged.
    """
    if model is None:
        # No model provided: skip
        return image

    # Example for a PyTorch model:
    # import torch
    # from torchvision import transforms
    # preprocess = transforms.Compose([
    #     transforms.ToTensor(),
    # ])
    # input_t = preprocess(image).unsqueeze(0).to(device)
    # with torch.no_grad():
    #     output_t = model(input_t)
    # denoised = output_t.squeeze().cpu().numpy().transpose(1,2,0)
    # denoised = (denoised * 255).astype(np.uint8)
    # return denoised

    # If you implement a custom denoiser, replace above with actual inference.
    return image