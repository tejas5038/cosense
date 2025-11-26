from typing import List

def accuracy(pred: List[str], target: List[str]) -> float:
    assert len(pred) == len(target)
    if not pred:
        return 0.0
    correct = sum(int(p == t) for p, t in zip(pred, target))
    return correct / len(pred)
