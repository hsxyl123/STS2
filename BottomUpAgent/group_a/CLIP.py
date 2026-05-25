from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from PIL import Image

try:
    import torch
except Exception:
    torch = None

try:
    import clip
except Exception:
    clip = None


class CLIPModel:
    def __init__(self, model_name: str = "ViT-B/32", use_gpu: bool = True) -> None:
        if torch is None:
            raise ImportError("PyTorch 未安装，无法使用 CLIP")
        if clip is None:
            raise ImportError("openai-clip 未安装，请运行: pip install git+https://github.com/openai/CLIP.git")

        self.device = torch.device("cuda" if torch.cuda.is_available() and use_gpu else "cpu")
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        self.model.eval()
        logging.info("CLIP 初始化完成, model=%s, device=%s", model_name, self.device)

    def encode_image(self, img_cv: np.ndarray) -> np.ndarray:
        pil_img = Image.fromarray(img_cv.astype("uint8"), mode="RGB")
        image = self.preprocess(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.model.encode_image(image)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy()

    def encode_text(self, text_query: str, max_length: int = 77) -> np.ndarray:
        text_query = text_query[:max_length]
        with torch.no_grad():
            text_tokens = clip.tokenize([text_query]).to(self.device)
            text_features = self.model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features.cpu().numpy()
