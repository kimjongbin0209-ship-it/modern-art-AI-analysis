import gc

import numpy as np
from PIL import Image

from .study import atomic_path, image_rgb


ENCODERS = ("dinov2", "siglip2")


def unit_rows(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(matrix).all() or np.any(norms <= 0):
        raise ValueError("Image encoder produced a nonfinite or zero embedding.")
    return matrix / norms


def mock_features(image):
    rgb = np.asarray(image.resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    return rgb.ravel()


def encode_batch(rows, run, encoder, device, batch_size):
    import torch
    from transformers import AutoImageProcessor, AutoModel

    spec = run.settings["models"][encoder]
    print(f"Embedding with {spec['id']} at {spec['revision'][:10]} on {device}", flush=True)
    processor = AutoImageProcessor.from_pretrained(spec["id"], revision=spec["revision"], use_fast=False)
    model = AutoModel.from_pretrained(
        spec["id"], revision=spec["revision"], use_safetensors=True,
    ).eval().to(device=device, dtype=torch.float32)
    with torch.inference_mode():
        for first in range(0, len(rows), batch_size):
            batch = rows[first:first + batch_size]
            images = [image_rgb(run.image_path(row)) for row in batch]
            inputs = processor(images=images, return_tensors="pt").to(device)
            if encoder == "dinov2":
                features = model(**inputs).last_hidden_state[:, 0]
            else:
                features = model.get_image_features(**inputs)
                if not isinstance(features, torch.Tensor):
                    features = features.pooler_output
            vectors = unit_rows(features.float().cpu().numpy())
            yield from zip(batch, vectors, strict=True)
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def embeddings(run, rows, encoder, device="cuda", batch_size=8):
    if encoder not in ENCODERS:
        raise ValueError(f"Unknown encoder {encoder}.")
    cached = {}
    pending = {}
    mock = run.settings["backend"] == "mock"
    revision = run.settings["models"][encoder]["revision"]
    cache = run.path / "embeddings" / ("mock" if mock else encoder) / revision
    for row in rows:
        key = run.image_hash(row)
        path = cache / f"{key}.npy"
        if path.is_file():
            cached[key] = np.load(path, allow_pickle=False)
        else:
            pending.setdefault(key, row)
    if pending:
        if mock:
            output = (
                (row, unit_rows([mock_features(image_rgb(run.image_path(row)))])[0])
                for row in pending.values()
            )
        else:
            output = encode_batch(list(pending.values()), run, encoder, device, batch_size)
        for row, vector in output:
            cached[row["sha256"]] = vector
            with atomic_path(cache / f"{row['sha256']}.npy") as temp_path, temp_path.open("wb") as stream:
                np.save(stream, vector, allow_pickle=False)
    return np.stack([cached[row["sha256"]] for row in rows])
