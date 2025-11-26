from typing import Dict, Any, List
import torch
import torch.nn.functional as F

from .vision_encoder import DummyVisionEncoder
from .llm_policy import DummyLLMPolicy
from .sensing_ops import apply_crop, apply_zoom, apply_segment, apply_ocr

ANSWER_VOCAB = ["0", "1", "2", "3", "4", "5", "yes", "no", "unknown"]

class CoSenseAgent(torch.nn.Module):
    """Closed-loop CoSense agent for single-image VQA episodes."""

    def __init__(self, config, device: torch.device):
        super().__init__()
        self.config = config
        self.device = device

        dim = config["model"]["vision_dim"]
        text_dim = config["model"]["text_dim"]
        hidden_dim = config["model"]["hidden_dim"]
        actions = config["sensing"]["actions"]

        self.vision = DummyVisionEncoder(in_channels=3, dim=dim)
        self.policy = DummyLLMPolicy(
            vision_dim=dim,
            text_dim=text_dim,
            hidden_dim=hidden_dim,
            actions=actions,
            answer_vocab=ANSWER_VOCAB,
        )

        self.text_dim = text_dim
        self.max_steps = config["sensing"]["max_steps"]
        self.zoom_factor = config["sensing"]["zoom_factor"]

        self.to(device)

    def forward_episode(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        images = batch["image"].to(self.device)
        questions: List[str] = batch["question"]
        answers: List[str] = batch["answer"]

        B = images.shape[0]
        assert B == 1, "Toy agent currently assumes batch_size=1"

        img = images[0]
        cur_img = img
        last_policy_out = None
        ocr_texts = []

        for _ in range(self.max_steps):
            _, pooled = self.vision(cur_img.unsqueeze(0))
            policy_out = self.policy(pooled, questions, self.text_dim)
            last_policy_out = policy_out
            action = policy_out.action

            if action == "crop":
                cur_img = apply_crop(cur_img, policy_out.region)
            elif action == "zoom":
                cur_img = apply_zoom(cur_img, factor=self.zoom_factor)
            elif action == "segment":
                cur_img = apply_segment(cur_img)
            elif action == "ocr":
                text = apply_ocr(cur_img)
                ocr_texts.append(text)

        answer_logits = last_policy_out.answer_logits
        answer_idx = answer_logits.argmax(dim=-1)[0].item()
        pred_answer = ANSWER_VOCAB[answer_idx]

        target_idx = []
        for a in answers:
            if a in ANSWER_VOCAB:
                target_idx.append(ANSWER_VOCAB.index(a))
            else:
                target_idx.append(ANSWER_VOCAB.index("unknown"))
        target = torch.tensor(target_idx, dtype=torch.long, device=self.device)

        loss = F.cross_entropy(answer_logits, target)

        return {
            "loss": loss,
            "pred_answer": pred_answer,
            "target_answer": answers[0],
            "ocr_texts": ocr_texts,
        }
