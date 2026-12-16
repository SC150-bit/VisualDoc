"""Optional ColQwen2 backend (BACKEND=colqwen). Needs a GPU (or lots of RAM). Not for Render free tier."""
import io
import numpy as np
import torch
from PIL import Image
from colpali_engine.models import ColQwen2, ColQwen2Processor

MODEL = "vidore/colqwen2-v1.0"
_m = _p = None


def load():
    global _m, _p
    if _m is None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _m = ColQwen2.from_pretrained(MODEL, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32,
                                      device_map=dev).eval()
        _p = ColQwen2Processor.from_pretrained(MODEL)
    return _m, _p


def to_pil(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def encode_images(images):
    """-> list of (patch_vectors [n,128], (grid_h, grid_w)); only image-patch tokens are kept."""
    m, p = load()
    pad_id = p.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    out = []
    for im in images:
        b = p.process_images([im]).to(m.device)
        with torch.no_grad():
            e = m(**b)[0]
        v = e[b["input_ids"][0] == pad_id].float().cpu().numpy()
        _, h, w = b["image_grid_thw"][0].tolist()
        gh, gw = h // 2, w // 2  # 2x2 spatial merge in Qwen2-VL
        if gh * gw != len(v):
            gh = gw = int(len(v) ** 0.5)
            v = v[: gh * gw]
        out.append((v, (gh, gw)))
    return out


def encode_query(text: str) -> np.ndarray:
    m, p = load()
    b = p.process_queries([text]).to(m.device)
    with torch.no_grad():
        return m(**b)[0].float().cpu().numpy()


def heat_boxes(q_vecs: np.ndarray, page_vecs: np.ndarray, grid, top: int = 14):
    """Query-token x patch similarity -> the patches that best match any query token, as normalised boxes."""
    gh, gw = grid
    s = (q_vecs @ page_vecs.T).max(axis=0)
    s = (s - s.min()) / (s.max() - s.min() + 1e-9)
    return [{"x": (i % gw) / gw, "y": (i // gw) / gh, "w": 1 / gw, "h": 1 / gh, "s": float(s[i])}
            for i in np.argsort(-s)[:top]]
