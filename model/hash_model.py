import os
import logging
import torch
import torch.nn as nn
from utils import get_logger, get_summary_writer


class _HashHead(nn.Module):
    def __init__(self, input_dim: int, hash_lens: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, 2048)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(2048, input_dim)
        self.out = nn.Linear(input_dim, hash_lens)
        self.tanh = nn.Tanh()

    def forward(self, x):
        h = self.norm(x)
        h = self.fc2(self.drop(self.act(self.fc1(h))))
        return self.tanh(self.out(h))


class ImageMlp(_HashHead):
    def __init__(self, input_dim, hash_lens, dropout=0.1):
        super().__init__(input_dim, hash_lens, dropout)


class TextMlp(_HashHead):
    def __init__(self, input_dim, hash_lens, dropout=0.1):
        super().__init__(input_dim, hash_lens, dropout)


class BWSH(nn.Module):
    def __init__(
            self,
            outputDim: int = 64,
            clipPath: str = "./ViT-B-32.pt",
            writer=None,
            saveDir: str = "./result/log",
            logger: logging.Logger = None,
            is_train: bool = True,
            device=1,
            dropout: float = 0.1,
            **unused_kwargs,
    ):
        super().__init__()
        os.makedirs(saveDir, exist_ok=True)
        self.logger = logger if logger is not None else get_logger(
            os.path.join(saveDir, "train.log" if is_train else "test.log")
        )
        self.writer = (
            writer if writer is not None and is_train
            else get_summary_writer(os.path.join(saveDir, "tensorboard"))
        )
        self.device = device

        self.backbone_type = "clip"
        self.embedDim, self.clip = self.load_clip(clipPath)
        self.image_hash = ImageMlp(self.embedDim, outputDim, dropout=dropout)
        self.text_hash = TextMlp(self.embedDim, outputDim, dropout=dropout)

        if unused_kwargs:
            self.logger.info("Ignored unused model options: %s", ", ".join(sorted(unused_kwargs.keys())))

    def load_clip(self, clipPath: str):
        from model.clip.model import build_model

        try:
            model = torch.jit.load(clipPath, map_location="cpu").eval()
            state_dict = model.state_dict()
        except RuntimeError:
            state_dict = torch.load(clipPath, map_location="cpu")

        clip_model = build_model(state_dict)
        output_dim = state_dict["text_projection"].shape[1]
        self.logger.info(f"Loaded CLIP backbone: {clipPath}, output_dim={output_dim}")
        return output_dim, clip_model

    def train(self, mode: bool = True):
        super().train(mode)
        return self

    def eval(self):
        super().eval()
        self.image_hash.eval()
        self.text_hash.eval()
        return self

    def encoding(
            self,
            image: torch.Tensor,
            text,
            m1: torch.Tensor = None,
            m2: torch.Tensor = None,
            return_local: bool = False,
            label: torch.Tensor = None,
            **unused_kwargs,
    ):
        image_embed = self.clip.encode_image(image)
        text_embed = self.clip.encode_text(text)
        image_hash = self.image_hash(image_embed)
        text_hash = self.text_hash(text_embed)

        if return_local:
            aux = {
                "image_global_feat": image_embed,
                "text_global_feat": text_embed,
                "image_global_hash": image_hash,
                "text_global_hash": text_hash,
                "image_hash_input_feat": image_embed,
                "text_hash_input_feat": text_embed,
                "backbone_type": self.backbone_type,
            }
            return image_hash, text_hash, aux

        return image_hash, text_hash

    def forward(
            self,
            image: torch.Tensor,
            text,
            m1: torch.Tensor = None,
            m2: torch.Tensor = None,
            return_local: bool = False,
            label: torch.Tensor = None,
            **unused_kwargs,
    ):
        return self.encoding(
            image,
            text,
            m1=m1,
            m2=m2,
            return_local=return_local,
            label=label,
            **unused_kwargs,
        )
