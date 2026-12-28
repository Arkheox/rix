"""Model weights and the small learned models used by the pipeline.

They are downloaded once from the Hugging Face model repository and cached locally.
Set RIX_ASSETS to a folder that already contains the files to work fully offline.
"""
import os

REPO_ID = os.environ.get("RIX_REPO", "PerfectWin/rix-model")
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


def fetch_assets(folder=None):
    """Return {role: local path} for every file in FILES."""
    folder = folder or os.environ.get("RIX_ASSETS")
    if folder:
        out = {k: os.path.join(folder, v) for k, v in FILES.items()}
        if not os.path.exists(out["weights"]):      # flat folder: every file side by side
            out["weights"] = os.path.join(folder, os.path.basename(FILES["weights"]))
        missing = [p for p in out.values() if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"missing model files: {missing}")
        return out
    from huggingface_hub import hf_hub_download
    files = dict(FILES)
    if REVISION.startswith("v0."):                  # releases before v2 keep their weights at the root
        files["weights"] = os.path.basename(files["weights"])
    return {k: hf_hub_download(REPO_ID, v, revision=REVISION) for k, v in files.items()}
