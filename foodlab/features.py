"""Frozen features: run a pre-trained model once per photo and keep its activations.

Two kinds of backbone:
  * a vision foundation model (DINOv2): image -> ViT layers -> patch tokens
  * a vision-language model (Qwen3-VL, Gemma 4): image -> vision tower -> projector -> LLM layers

Nothing is trained here. Each function returns {feature_name: array [n_images, dim]} and
``save_features`` / ``load_features`` keep them in cache/features/<backbone>.npz.

Feature names say where the activation was read and how tokens were pooled:
  L06_cls        DINOv2 layer 6, the [CLS] token
  L06_mean       DINOv2 layer 6, mean of all patch tokens
  vision_L11     VLM vision tower block 11, mean of patch tokens
  llm_L14_img    VLM language model layer 14, mean over the image-token positions
  llm_L14_last   VLM language model layer 14, the last token (after reading image + prompt)
"""
import os

import numpy as np
from PIL import Image

from .data import ROOT
from .vlm import pick_device, user_message

FEATURE_DIR = os.path.join(ROOT, "cache", "features")


def save_features(name, ids, feats):
    os.makedirs(FEATURE_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(FEATURE_DIR, name + ".npz"), ids=np.array(ids),
                        **{k: v.astype(np.float16) for k, v in feats.items()})


def load_features(name):
    """Returns (ids, {feature_name: float32 array})."""
    z = np.load(os.path.join(FEATURE_DIR, name + ".npz"), allow_pickle=False)
    return [str(i) for i in z["ids"]], {k: z[k].astype(np.float32) for k in z.files if k != "ids"}


def available():
    return sorted(f[:-4] for f in os.listdir(FEATURE_DIR) if f.endswith(".npz")) if os.path.isdir(FEATURE_DIR) else []


# ------------------------------------------------------------------ vision foundation model
def extract_dino(image_paths, model_id="facebook/dinov2-small", layers=None, device=None, batch_size=16,
                 progress=True):
    """DINOv2 features from several layers. layers=None keeps every layer (0 = patch embedding)."""
    import torch
    from transformers import AutoImageProcessor, AutoModel
    device = device or pick_device()
    proc = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()       # frozen: eval mode, no gradients
    out = {}
    for i in _batches(len(image_paths), batch_size, progress, model_id):
        imgs = [Image.open(p).convert("RGB") for p in image_paths[i:i + batch_size]]
        with torch.no_grad():
            hs = model(**proc(images=imgs, return_tensors="pt").to(device), output_hidden_states=True).hidden_states
        for li in (layers if layers is not None else range(len(hs))):
            h = hs[li].float()                                           # [batch, 1 + n_patches, dim]
            out.setdefault("L%02d_cls" % li, []).append(h[:, 0].cpu().numpy())
            out.setdefault("L%02d_mean" % li, []).append(h[:, 1:].mean(1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


# ------------------------------------------------------------------ vision-language model
def vision_blocks(model):
    """The list of transformer blocks of the VLM's vision tower (the longest ModuleList in it)."""
    import torch.nn as nn
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and any(k in name.lower() for k in ("visual", "vision")) \
                and "audio" not in name.lower() and (best is None or len(mod) > len(best[1])):
            best = (name, mod)
    if best is None:
        raise RuntimeError("no vision tower found")
    return best


def extract_vlm(vlm, image_paths, prompt="What food is on this plate, and how much of each?",
                vision_layers=None, llm_layers=None, progress=True):
    """Read activations of a VLM at several depths, in ONE forward pass per image.

    Vision-tower blocks are read with forward hooks; language-model layers with
    output_hidden_states=True. No text is generated.
    """
    import torch
    vlm.load()
    model = vlm.model
    name, blocks = vision_blocks(model)
    n_v = len(blocks)
    vision_layers = vision_layers or sorted({n_v // 4 - 1, n_v // 2 - 1, 3 * n_v // 4 - 1, n_v - 1})
    grabbed = {}

    def hook(li):
        def fn(_module, _inp, output):
            grabbed[li] = (output[0] if isinstance(output, (tuple, list)) else output).detach()
        return fn

    handles = [blocks[li].register_forward_hook(hook(li)) for li in vision_layers]
    image_token = getattr(model.config, "image_token_id", None)
    out = {}
    try:
        for i in _batches(len(image_paths), 1, progress, vlm.model_id):
            inputs = vlm.prepare([user_message(prompt, Image.open(image_paths[i]).convert("RGB"))])
            with torch.no_grad():
                res = model(**inputs, output_hidden_states=True)
            for li in vision_layers:
                h = grabbed[li].float()
                out.setdefault("vision_L%02d" % li, []).append(h.reshape(-1, h.shape[-1]).mean(0).cpu().numpy())
            hs = res.hidden_states                                       # embeddings + one entry per LLM layer
            n_l = len(hs) - 1
            layers = llm_layers or sorted({0, n_l // 4, n_l // 2, 3 * n_l // 4, n_l})
            is_img = (inputs["input_ids"][0] == image_token) if image_token is not None else None
            for li in layers:
                h = hs[li][0].float()                                    # [n_tokens, dim]
                if is_img is not None and bool(is_img.any()):
                    out.setdefault("llm_L%02d_img" % li, []).append(h[is_img].mean(0).cpu().numpy())
                out.setdefault("llm_L%02d_last" % li, []).append(h[-1].cpu().numpy())
    finally:
        for hnd in handles:
            hnd.remove()
    return {k: np.stack(v) for k, v in out.items()}


def _batches(n, size, progress, label):
    rng = range(0, n, size)
    if progress:
        try:
            from tqdm.auto import tqdm
            return tqdm(rng, desc=label.split("/")[-1])
        except ImportError:
            pass
    return rng
