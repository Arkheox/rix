"""Model weights and the small learned models used by the pipeline.

They are downloaded once from the Hugging Face model repository and cached locally.
Set RIX_ASSETS to a folder that already contains the files to work fully offline.
"""
import json
import os

REPO_ID = os.environ.get("RIX_REPO", "arkheox/rix-model")
# RiX 2.3 (training run "v2.3d"), pinned to an exact commit so that a given version of the code always gives the same result.
# RIX_REVISION=v0.8 (or v0.7) brings back an earlier model.
REVISION = os.environ.get("RIX_REVISION", "da17396908f77b6315a0cdbff29644eff0a660e3")
FILES = {
    "weights": "v2.3d/best_fp16.pt",    # segmentation network (affinities + faults)
    "naming": "naming_model.pkl",       # text -> polygon scorer
    "ranker": "legend_ranker_sw.pkl",   # (polygon, code) ranker, trained with real printed legends
    "code_reader": "code_reader.pt",    # reader of geological unit codes (Є, Ʀ, superscripts, small capitals)
    "swatch_encoder": "swatch_enc.pt",  # learned legend-swatch / polygon comparator (colour + pattern)
    "water": "water_model.pkl",         # water / outside-the-map regions
    "propagation": "prop_model.pkl",    # colour propagation decision model
}
# Short description of the model (version, network settings). Optional: RiX works the same without it.
# It is also the file Hugging Face looks at to count the downloads of a model.
CONFIG = "config.json"


def fetch_assets(folder=None):
    """Return {role: local path} for every file in FILES, plus "config" when config.json is available."""
    folder = folder or os.environ.get("RIX_ASSETS")
    if folder:
        out = {k: os.path.join(folder, v) for k, v in FILES.items()}
        if not os.path.exists(out["weights"]):      # flat folder: every file side by side
            out["weights"] = os.path.join(folder, os.path.basename(FILES["weights"]))
        missing = [p for p in out.values() if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"missing model files: {missing}")
        if os.path.exists(os.path.join(folder, CONFIG)):
            out["config"] = os.path.join(folder, CONFIG)
        return out
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    def cached(name):
        path = try_to_load_from_cache(REPO_ID, name, revision=REVISION)
        return path if isinstance(path, str) else None      # None, or a marker meaning "not in the repository"

    files = dict(FILES)
    if REVISION.startswith("v0."):                  # releases before v2 keep their weights at the root
        files["weights"] = os.path.basename(files["weights"])
    downloading = any(cached(v) is None for v in files.values())
    out = {k: hf_hub_download(REPO_ID, v, revision=REVISION) for k, v in files.items()}
    config = cached(CONFIG)
    if config is None and downloading:              # asked once, with the model itself: later runs stay fully offline
        try:
            config = hf_hub_download(REPO_ID, CONFIG, revision=REVISION)
        except Exception:                           # not in this revision, or network lost: the model is complete without it
            config = None
    if config:
        out["config"] = config
    return out


def load_config(assets):
    """Content of config.json as a dict, or {} when it is missing or unreadable. `assets` comes from fetch_assets()."""
    try:
        with open(assets["config"], encoding="utf-8") as fh:
            config = json.load(fh)
    except (KeyError, OSError, ValueError):
        return {}
    return config if isinstance(config, dict) else {}
