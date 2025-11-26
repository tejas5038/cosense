import random
from typing import Dict, Any
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageDraw

class ToyVQADataset(Dataset):
    """Synthetic toy VQA dataset with simple colored shapes.

    Used to drive the full CoSense pipeline without heavy datasets.
    """

    COLORS = ["red", "green", "blue", "yellow"]
    SHAPES = ["circle", "square"]

    def __init__(self, size: int = 1000, image_size: int = 224, seed: int = 42):
        super().__init__()
        self.size = size
        self.image_size = image_size
        random.seed(seed)
        self.samples = [self._make_sample() for _ in range(size)]

    def _make_sample(self) -> Dict[str, Any]:
        W = H = self.image_size
        img = Image.new("RGB", (W, H), color="white")
        draw = ImageDraw.Draw(img)

        num_shapes = random.randint(1, 3)
        shapes = []
        for _ in range(num_shapes):
            color = random.choice(self.COLORS)
            shape = random.choice(self.SHAPES)
            x0 = random.randint(10, W - 60)
            y0 = random.randint(10, H - 60)
            x1 = x0 + random.randint(30, 80)
            y1 = y0 + random.randint(30, 80)

            if shape == "circle":
                draw.ellipse((x0, y0, x1, y1), fill=color)
            else:
                draw.rectangle((x0, y0, x1, y1), fill=color)

            shapes.append((shape, color))

        q_type = random.choice(["count", "color_presence"])
        if q_type == "count":
            question = "How many shapes are there?"
            answer = str(num_shapes)
        else:
            color = random.choice(self.COLORS)
            question = f"Is there a {color} shape?"
            answer = "yes" if any(c == color for (_, c) in shapes) else "no"

        return {
            "pil_image": img,
            "question": question,
            "answer": answer,
            "meta": {
                "num_shapes": num_shapes,
                "shapes": shapes,
            },
        }

    def __len__(self):
        return self.size

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        img = sample["pil_image"]
        arr = np.array(img).astype("float32") / 255.0  # H,W,3
        tensor = torch.from_numpy(arr).permute(2, 0, 1)  # 3,H,W
        return {
            "image": tensor,
            "question": sample["question"],
            "answer": sample["answer"],
            "meta": sample["meta"],
        }
