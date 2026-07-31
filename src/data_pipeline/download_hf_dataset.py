"""
Download / cache a sign-language dataset from the Hugging Face Hub.

IMPORTANT — read before running:
No specific dataset is hardcoded as "the" dataset here. At the time this
project was scaffolded, several ASL datasets on the Hub had broken viewers,
unverifiable provenance, or near-zero community validation (likes/downloads
ratio). You must:

  1. Pick a dataset yourself (e.g. via huggingface.co/datasets, filtered by
     "sign-language" / "ASL" tags).
  2. Inspect it (see `inspect_dataset()` below) BEFORE trusting it — check
     that the Dataset Viewer actually renders, that labels look correct for
     a sample of rows, and that the license permits your use case.
  3. Only then run the download.

This script assumes the dataset is either:
  (a) a `datasets`-library-compatible dataset with video/label columns, or
  (b) a plain file dump you'll download and organize manually.
Adapt `_reorganize_into_gloss_folders()` to match the ACTUAL schema of
whatever dataset you choose — the version below is a reasonable but
UNVERIFIED default (video path column + word/gloss label column).
"""

import argparse
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from datasets import load_dataset

from src.utils.path_utils import load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def inspect_dataset(dataset_id: str, config_name: str = None, split: str = None):
    """
    Load a small slice of the dataset and print its structure so you can
    manually verify column names / label format before committing to it.
    Run this FIRST, standalone, before calling download_dataset().
    """
    logger.info(f"Inspecting dataset '{dataset_id}' (this may take a moment)...")
    try:
        ds = load_dataset(dataset_id, name=config_name, split=split or "train", streaming=True)
        sample = next(iter(ds))
        logger.info(f"Sample row keys: {list(sample.keys())}")
        for key, value in sample.items():
            preview = str(value)[:120]
            logger.info(f"  {key}: {type(value).__name__} = {preview}")
    except Exception as e:
        logger.error(
            f"Failed to load/stream dataset '{dataset_id}': {e}\n"
            "This may mean the dataset's viewer/parquet export is broken, "
            "the config/split name is wrong, or the dataset requires manual "
            "file download instead of the `datasets` library. Check the "
            "dataset page on huggingface.co directly."
        )
        raise


def download_dataset(dataset_id: str, config_name: str = None):
    """
    Download the full dataset repo into data/raw/external/<dataset_id>.
    Uses snapshot_download (raw files) rather than load_dataset() for full
    control over the resulting file layout, since video datasets often
    don't fit neatly into the `datasets` Arrow format.
    """
    cfg = load_config()
    target_dir = resolve_path(cfg["paths"]["raw_external_dir"], create=True) / dataset_id.replace("/", "__")

    logger.info(f"Downloading '{dataset_id}' to {target_dir} ...")
    snapshot_download(
        repo_id=dataset_id,
        repo_type="dataset",
        local_dir=str(target_dir),
        local_dir_use_symlinks=False,
    )
    logger.info("Download complete.")
    return target_dir


def _reorganize_into_gloss_folders(raw_dir: Path, label_column: str, video_column: str, out_dir: Path):
    """
    UNVERIFIED DEFAULT ASSUMPTION: expects a metadata file (csv/jsonl) inside
    raw_dir mapping video paths -> gloss labels, matching what `datasets`
    would expose as `label_column` / `video_column`.

    Reorganizes into:
        out_dir/
            <gloss_word_1>/
                clip_0001.mp4
                clip_0002.mp4
            <gloss_word_2>/
                ...

    This layout is what `landmark_extractor.py` expects downstream. If your
    chosen dataset has a different structure (e.g. one big video with
    timestamp annotations, as in continuous-signing corpora like
    PHOENIX-2014T), you will need to write a different reorganizer — this
    one only covers isolated-clip-per-gloss datasets.
    """
    import pandas as pd

    metadata_candidates = list(raw_dir.glob("*.csv")) + list(raw_dir.glob("*.jsonl"))
    if not metadata_candidates:
        raise FileNotFoundError(
            f"No .csv or .jsonl metadata file found in {raw_dir}. "
            "Inspect the dataset manually and adapt this function to its "
            "actual layout before proceeding."
        )

    meta_path = metadata_candidates[0]
    logger.info(f"Using metadata file: {meta_path}")
    df = pd.read_csv(meta_path) if meta_path.suffix == ".csv" else pd.read_json(meta_path, lines=True)

    if label_column not in df.columns or video_column not in df.columns:
        raise KeyError(
            f"Expected columns '{label_column}' and '{video_column}' not found. "
            f"Actual columns: {list(df.columns)}. Update --label-column / "
            "--video-column to match, or edit this function."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    moved, skipped = 0, 0
    for _, row in df.iterrows():
        gloss = str(row[label_column]).strip().upper().replace(" ", "_")
        src_video = raw_dir / str(row[video_column])
        if not src_video.exists():
            skipped += 1
            continue
        dest_dir = out_dir / gloss
        dest_dir.mkdir(exist_ok=True)
        shutil.copy2(src_video, dest_dir / src_video.name)
        moved += 1

    logger.info(f"Reorganized {moved} clips into gloss folders under {out_dir} ({skipped} skipped/missing).")


def main():
    parser = argparse.ArgumentParser(description="Download and organize a sign-language dataset from HF Hub.")
    parser.add_argument("--dataset", required=True, help="HF dataset id, e.g. 'author/dataset-name'")
    parser.add_argument("--config-name", default=None, help="Dataset config name, if applicable")
    parser.add_argument("--inspect-only", action="store_true", help="Only inspect schema, don't download")
    parser.add_argument("--label-column", default="gloss", help="Column name containing the gloss/word label")
    parser.add_argument("--video-column", default="video_path", help="Column name containing the video path")
    args = parser.parse_args()

    if args.inspect_only:
        inspect_dataset(args.dataset, args.config_name)
        return

    inspect_dataset(args.dataset, args.config_name)
    raw_dir = download_dataset(args.dataset, args.config_name)

    cfg = load_config()
    out_dir = resolve_path(cfg["paths"]["raw_external_dir"], create=True) / "gloss_organized"
    _reorganize_into_gloss_folders(raw_dir, args.label_column, args.video_column, out_dir)


if __name__ == "__main__":
    main()
