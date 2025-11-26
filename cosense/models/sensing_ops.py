from typing import Tuple
import numpy as np
import torch
from PIL import Image

def tensor_to_pil(img: torch.Tensor) -> Image.Image:
    c, h, w = img.shape
    arr = (img.clamp(0, 1) * 255.0).byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)

def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.array(img).astype("float32") / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1)
    return t

def apply_crop(img: torch.Tensor, region: Tuple[float, float, float, float]) -> torch.Tensor:
    pil = tensor_to_pil(img)
    w, h = pil.size
    x0, y0, x1, y1 = region
    left = int(x0 * w)
    top = int(y0 * h)
    right = int(x1 * w)
    bottom = int(y1 * h)
    left, top = max(0, left), max(0, top)
    right, bottom = min(w, right), min(h, bottom)
    if right <= left or bottom <= top:
        return img
    cropped = pil.crop((left, top, right, bottom))
    resized = cropped.resize((w, h), Image.BILINEAR)
    return pil_to_tensor(resized)

def apply_zoom(img: torch.Tensor, factor: float = 1.5) -> torch.Tensor:
    pil = tensor_to_pil(img)
    w, h = pil.size
    new_w = int(w / factor)
    new_h = int(h / factor)
    left = (w - new_w) // 2
    top = (h - new_h) // 2
    cropped = pil.crop((left, top, left + new_w, top + new_h))
    resized = cropped.resize((w, h), Image.BILINEAR)
    return pil_to_tensor(resized)

def apply_segment(img: torch.Tensor) -> torch.Tensor:
    # Toy segmentation: identity
    return img

def apply_ocr(img: torch.Tensor) -> str:
    # Toy OCR: constant string
    return "dummy_ocr_text"
