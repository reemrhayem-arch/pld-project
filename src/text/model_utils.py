"""Loading helper for older Hugging Face checkpoints."""
import logging

log = logging.getLogger(__name__)


def ensure_loadable(model_name: str) -> None:
    """Re-save a legacy CAMeL-Lab checkpoint so that recent torch versions can load it.

    CAMeL sentiment models ship in the pre-1.6 torch format, which the default
    weights_only=True loader rejects. A full load is only done for this trusted source.
    """
    if not model_name.startswith("CAMeL-Lab/"):
        return
    import torch
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(model_name, "pytorch_model.bin")
    with open(path, "rb") as handle:
        if handle.read(2) == b"PK":  # already in the new zip format
            return
    torch.save(torch.load(path, map_location="cpu", weights_only=False), path)
    log.info("Converted %s to the current torch format", model_name)
