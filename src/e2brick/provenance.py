"""Frozen model, dataset and source identities from the paper runs."""

import hashlib
import json
from importlib.resources import files
from pathlib import Path


def environment():
    return json.loads(files("e2brick").joinpath("environment.json").read_text(encoding="utf-8"))


def brickgpt_source():
    import brickgpt

    package = Path(next(iter(brickgpt.__path__)))
    expected = environment()["upstream_hashes"]
    for name, digest in expected.items():
        path = package / name.removeprefix("src/brickgpt/")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"BrickGPT source mismatch at {path}")
    return expected


def model_identity():
    from huggingface_hub.constants import HF_HUB_CACHE, HF_HUB_OFFLINE

    if not HF_HUB_OFFLINE:
        raise RuntimeError("Set HF_HUB_OFFLINE=1 after preparing the pinned model cache")
    expected = environment()["model_identity"]
    cache = Path(HF_HUB_CACHE)
    adapter = cache / "models--AvaLovelace--BrickGPT"
    base = cache / "models--meta-llama--Llama-3.2-1B-Instruct"
    for repo, key in [(adapter, "adapter_revision"), (base, "base_revision")]:
        ref = repo / "refs/main"
        if not ref.is_file() or ref.read_text().strip() != expected[key]:
            raise RuntimeError(f"Expected {ref} to resolve to {expected[key]}")
    snapshot = adapter / "snapshots" / expected["adapter_revision"]
    for name, key in [
        ("adapter_model.safetensors", "adapter_sha256"),
        ("tokenizer.json", "tokenizer_sha256"),
    ]:
        with (snapshot / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected[key]:
                raise RuntimeError(f"BrickGPT checkpoint file mismatch at {snapshot / name}")
    return expected
