import torch
from torch.utils.data import Dataset

class BaseVQADataset(Dataset):
    """Abstract base class for CoSense-style VQA datasets.

    Subclasses must implement __len__ and __getitem__ and return a dict:

        {
            "image": Tensor[C, H, W],
            "question": str,
            "answer": str,
            "meta": {...}   # optional
        }
    """

    def __init__(self):
        super().__init__()

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, idx):
        raise NotImplementedError
