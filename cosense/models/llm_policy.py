from dataclasses import dataclass
from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class PolicyOutput:
    action: str
    region: Tuple[float, float, float, float]
    answer_logits: torch.Tensor

class DummyLLMPolicy(nn.Module):
    """Toy LLM-controlled sensing policy with MLP.

    In a real implementation, replace this with a proper LLM.
    """

    def __init__(self, vision_dim: int, text_dim: int, hidden_dim: int,
                 actions: List[str], answer_vocab: List[str]):
        super().__init__()
        self.actions = actions
        self.answer_vocab = answer_vocab

        self.q_embed = nn.Linear(text_dim, hidden_dim)
        self.v_embed = nn.Linear(vision_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, hidden_dim)

        self.action_head = nn.Linear(hidden_dim, len(actions))
        self.region_head = nn.Linear(hidden_dim, 4)
        self.answer_head = nn.Linear(hidden_dim, len(answer_vocab))

    def encode_question(self, questions: List[str], device: torch.device, text_dim: int) -> torch.Tensor:
        max_len = 64
        batch_size = len(questions)
        feat = torch.zeros(batch_size, max_len, device=device)
        for i, q in enumerate(questions):
            for j, ch in enumerate(q[:max_len]):
                feat[i, j] = (ord(ch) % 97) / 32.0
        pooled = feat.mean(dim=1, keepdim=False)
        return pooled.unsqueeze(-1).repeat(1, text_dim)

    def forward(self,
                pooled_vision: torch.Tensor,
                questions: List[str],
                text_dim: int) -> PolicyOutput:
        device = pooled_vision.device
        q_enc = self.encode_question(questions, device, text_dim)
        h_v = self.v_embed(pooled_vision)
        h_q = self.q_embed(q_enc)
        h = torch.tanh(self.fc(h_v + h_q))

        action_logits = self.action_head(h)
        region_raw = self.region_head(h)
        region = torch.sigmoid(region_raw)

        answer_logits = self.answer_head(h)

        action_idx = action_logits.argmax(dim=-1)[0].item()
        action = self.actions[action_idx]
        r = region[0].detach().cpu().tolist()
        region_tuple = (r[0], r[1], r[2], r[3])

        return PolicyOutput(
            action=action,
            region=region_tuple,
            answer_logits=answer_logits,
        )
