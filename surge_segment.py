"""Get surge_h.safetensors from https://huggingface.co/CAMMA-public/SURGE.
Put one folder per patient in ../train. Pair each .jpg with a matching grayscale
.png mask (255 tumor, 0 background, 128 ignore). Keep patient files outside Git.

    pip install safetensors opencv-python-headless
    pip install --no-deps ./external/dinov3
    python surge_segment.py fit ../surge_h.safetensors ../head.safetensors ../train
    python surge_segment.py predict ../surge_h.safetensors ../head.safetensors ../image.jpg ../mask.png
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file, save_file
from torchvision.transforms.functional import normalize, to_tensor

from insid3_debias import IMAGENET_MEAN, IMAGENET_STD

GRID = (40, 72)
POSITIONAL_DIMS = 500


def load_encoder(weights, device="cpu"):
    from dinov3.models.vision_transformer import DinoVisionTransformer

    with torch.device("meta"):
        model = DinoVisionTransformer(
            embed_dim=1280, depth=32, num_heads=20, ffn_ratio=6,
            ffn_layer="swiglu", n_storage_tokens=4, layerscale_init=1e-5,
        )
    model.load_state_dict(load_file(weights), assign=True)
    return model.eval().requires_grad_(False).to(device)


def _features(model, image):
    size = (GRID[1] * 16, GRID[0] * 16)
    rgb = image.convert("RGB").resize(size, Image.Resampling.BICUBIC)
    x = normalize(to_tensor(rgb), IMAGENET_MEAN, IMAGENET_STD)
    layers = model.get_intermediate_layers(x[None].to(model.cls_token.device), n=[15, 31])
    return tuple(F.normalize(layer[0].cpu(), dim=-1) for layer in layers)


def _average(samples):
    """Average first and second moments without keeping the training patches."""
    mean = second = count = 0
    for m, s in samples:
        mean += m
        second += s
        count += 1
    if not count:
        raise ValueError("Each training group needs a labeled image with both classes")
    return mean / count, second / count


def _moments(model, projection, pairs):
    for image_path, mask_path in pairs:
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            y = np.asarray(mask)
            if mask.mode != "L" or mask.size != image.size or not np.isin(y, [0, 128, 255]).all():
                raise ValueError("Expected a matching grayscale mask with values 0, 128 or 255")
            if not (y == 255).any() or not (y == 0).any():
                continue
            middle, _ = _features(model, image)
        x = F.normalize(middle @ projection, dim=-1).double()
        # Keep fractional coverage at boundaries. Each class gets equal weight.
        coverage = np.stack([y == 0, y == 255], axis=-1).astype(np.float32)
        mass = cv2.resize(coverage, GRID[::-1], interpolation=cv2.INTER_AREA)
        weights = torch.from_numpy(mass.reshape(-1, 2).T).double()
        weights /= weights.sum(1, keepdim=True)
        yield weights @ x, x.T @ (weights[:, :, None] * x)


@torch.inference_mode()
def fit(model, patients):
    """Each patient supplies an iterable of (image, mask) paths."""
    # Remove the leading positional directions (INSID3). Save the basis with the head.
    blank, _ = _features(model, Image.new("RGB", (1, 1)))
    basis, _, _ = torch.linalg.svd((blank - blank.mean(0)).T, full_matrices=False)
    projection = basis[:, POSITIONAL_DIMS:].contiguous()
    means, second = _average(_average(_moments(model, projection, pairs)) for pairs in patients)

    # Regularized linear discriminant. Map the class means to -1 and +1.
    covariance = (second - means[:, :, None] * means[:, None, :]).mean(0)
    covariance.diagonal().add_(covariance.diagonal().mean())
    delta = means[1] - means[0]
    if not delta.any() or covariance.trace() <= 0:
        raise ValueError("Need distinct classes and nonzero within-class variance")
    w = torch.linalg.solve(covariance, delta)
    w = 2 * w / (w @ delta)
    return {"projection": projection, "weight": w.float(), "bias": -(means.mean(0) @ w).float()}


def _field(path):
    """Estimate the camera opening from the current image only."""
    gray = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if gray is None:
        raise ValueError("Cannot read the camera image")
    bright = cv2.morphologyEx((gray > 12).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    edges, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not edges or max(map(cv2.contourArea, edges)) < gray.size * 0.1:
        return torch.ones(GRID).flatten()
    field = np.zeros_like(gray)
    cv2.drawContours(field, [max(edges, key=cv2.contourArea)], 0, 1, -1)
    field = cv2.erode(field, np.ones((3, 3), np.uint8))
    visible = cv2.resize(field.astype(np.float32), GRID[::-1], interpolation=cv2.INTER_AREA)
    return torch.from_numpy(visible.ravel())


def _refine(score, features, visible):
    """Average the linear score and a nearest-centroid score from this image."""
    weights = torch.stack([score, -score]).clamp_min(0) * visible
    mass = weights.sum(1, keepdim=True)
    if not mass.all():
        return score
    tumor, background = (weights / mass) @ features
    distance = (tumor - background).square().sum()
    if distance < torch.finfo(features.dtype).eps:
        return score
    to_background = (features - background).square().sum(1)
    to_tumor = (features - tumor).square().sum(1)
    return (score + (to_background - to_tumor) / distance) / 2


@torch.inference_mode()
def predict(model, head, path):
    """Return a boolean mask at the original image size. No prompts are needed."""
    with Image.open(path) as image:
        middle, final = _features(model, image)
        size = image.size
    x = F.normalize(middle @ head["projection"], dim=-1)
    score = x @ head["weight"] + head["bias"]
    refined = _refine(score, final, _field(path))
    probability = refined.sigmoid().reshape(GRID).numpy()
    return cv2.resize(probability, size, interpolation=cv2.INTER_LINEAR) > 0.5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=["fit", "predict"])
    parser.add_argument("weights", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("mask", nargs="?", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if (args.action == "predict") != (args.mask is not None):
        parser.error("Only predict takes an output mask path")
    if (args.mask or args.head).exists():
        parser.error("Choose an unused output path")
    encoder = load_encoder(args.weights, args.device)
    if args.action == "fit":
        folders = sorted(p for p in args.source.iterdir() if p.is_dir())
        groups = (
            [(p, p.with_suffix(".png")) for p in sorted(folder.glob("*.jpg"))]
            for folder in folders
        )
        save_file(fit(encoder, groups), args.head)
    else:
        result = predict(encoder, load_file(args.head), args.source)
        Image.fromarray(result.astype(np.uint8) * 255).save(args.mask, format="PNG")
