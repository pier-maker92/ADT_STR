"""Entrypoint for Narval/Slurm `$SCRATCH/scripts/run_job.sh`.

Bridges Hydra-style `key=value` CLI arguments emitted by `run_job.sh`
(`settings=...`, `training.dataset_name=...`, `training.wandb_run_name=...`,
`training.output_dir=...`, `hydra.run.dir=...`, plus arbitrary dotted overrides)
into `train.py`'s YAML-based `train(merged_cfg)` pipeline, and automatically
uses datasets / SoundFonts staged on fast local `$SLURM_TMPDIR`.
"""

import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train import train
from utils.config_utils import deep_merge_dicts, load_config_from_yaml

logger = logging.getLogger("run_train_job")


def _resolve_settings_path(settings_arg: str) -> Path:
    candidates = [
        Path(settings_arg),
        REPO_ROOT / settings_arg,
        REPO_ROOT / "configs" / "train" / f"{settings_arg}.yaml",
        REPO_ROOT / "configs" / "train" / settings_arg,
        REPO_ROOT / "configs" / "settings" / f"{settings_arg}.yaml",
        REPO_ROOT / "configs" / f"{settings_arg}.yaml",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Could not resolve settings '{settings_arg}'. Tried: {[str(c) for c in candidates]}"
    )


def _parse_value(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except Exception:
        return raw


def _set_nested(cfg: Dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cur = cfg
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def _find_staged_parquet_dir(dataset_name: str, configured_path: str) -> str:
    slurm_tmpdir = os.environ.get("SLURM_TMPDIR", "").strip()
    if not slurm_tmpdir:
        return configured_path

    candidates = [
        Path(slurm_tmpdir) / "datasets" / dataset_name,
        Path(slurm_tmpdir) / "datasets" / Path(configured_path).name,
        Path(slurm_tmpdir) / "datasets",
    ]
    for cand in candidates:
        if cand.is_dir() and any(cand.glob("*.parquet")):
            logger.info("Using staged Parquet directory on SLURM_TMPDIR: %s", cand)
            return str(cand)
    return configured_path


def _stage_soundfonts_to_tmpdir(sf_path: str) -> str:
    slurm_tmpdir = os.environ.get("SLURM_TMPDIR", "").strip()
    if not slurm_tmpdir or not sf_path:
        return sf_path
    src = Path(sf_path)
    if not src.exists():
        return sf_path
    if str(src).startswith(slurm_tmpdir):
        return sf_path

    dst_root = Path(slurm_tmpdir) / "adt_str_soundfonts"
    dst_root.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        dst_file = dst_root / src.name
        if not dst_file.exists():
            shutil.copy2(src, dst_file)
        logger.info("Staged SoundFont file to SLURM_TMPDIR: %s", dst_file)
        return str(dst_file)

    copied = 0
    for sf_file in sorted(src.glob("*.sf2")) + sorted(src.glob("*.SF2")) + sorted(src.glob("*.sf3")):
        dst_file = dst_root / sf_file.name
        if not dst_file.exists():
            shutil.copy2(sf_file, dst_file)
            copied += 1
    if any(dst_root.iterdir()):
        logger.info("Using staged SoundFonts on SLURM_TMPDIR: %s (%d copied)", dst_root, copied)
        return str(dst_root)
    return sf_path


def _stage_oneshot_hdf5_to_tmpdir(oneshot_path: str, sample_rate: int) -> str:
    slurm_tmpdir = os.environ.get("SLURM_TMPDIR", "").strip()
    if not slurm_tmpdir or not oneshot_path:
        return oneshot_path
    src_file = Path(f"{oneshot_path}@{sample_rate}.hdf5")
    if not src_file.is_file():
        return oneshot_path
    if str(src_file).startswith(slurm_tmpdir):
        return oneshot_path

    dst_root = Path(slurm_tmpdir) / "adt_str_oneshot"
    dst_root.mkdir(parents=True, exist_ok=True)
    dst_prefix = dst_root / Path(oneshot_path).name
    dst_file = Path(f"{dst_prefix}@{sample_rate}.hdf5")
    if not dst_file.exists():
        shutil.copy2(src_file, dst_file)
    logger.info("Using staged oneshot HDF5 on SLURM_TMPDIR: %s", dst_file)
    return str(dst_prefix)


def parse_hydra_args(argv: List[str]) -> Dict[str, Any]:
    settings_arg = None
    overrides: Dict[str, Any] = {}
    for arg in argv:
        if arg in ("-h", "--help"):
            print(
                "Usage: python run_train_job.py settings=<config_name> [section.key=value ...]"
            )
            sys.exit(0)
        if "=" in arg:
            k, v = arg.split("=", 1)
            k = k.lstrip("-")
            if k == "settings":
                settings_arg = v
            else:
                overrides[k] = _parse_value(v)
        elif settings_arg is None and not arg.startswith("-"):
            settings_arg = arg
    if not settings_arg:
        raise ValueError("Missing required `settings=<config_name>` argument")
    return {"settings": settings_arg, "overrides": overrides}


def build_merged_config(argv: List[str]) -> Dict[str, Any]:
    parsed = parse_hydra_args(argv)
    default_cfg_path = REPO_ROOT / "configs" / "config_default.yaml"
    settings_path = _resolve_settings_path(parsed["settings"])

    cfg = load_config_from_yaml(default_cfg_path)
    exp_cfg = load_config_from_yaml(settings_path)
    merged = deep_merge_dicts(cfg, exp_cfg)

    overrides = parsed["overrides"]
    staged_dataset_hint = None

    for key, val in overrides.items():
        if key in ("hydra.run.dir", "training.run_id"):
            continue
        if key == "training.dataset_name":
            staged_dataset_hint = str(val) if val else None
            continue
        if key == "training.wandb_run_name":
            if val:
                _set_nested(merged, "experiment.run_name", str(val))
            continue
        if key == "training.output_dir":
            if val:
                _set_nested(merged, "logging.output_dir", str(val))
            continue
        _set_nested(merged, key, val)

    # Resolve staged dataset on $SLURM_TMPDIR if copy_dataset.sh placed parquets there
    ds_cfg = merged.get("TrainDatasetConfig", {})
    if staged_dataset_hint and ds_cfg.get("dataset_path"):
        ds_cfg["dataset_path"] = _find_staged_parquet_dir(
            staged_dataset_hint, str(ds_cfg["dataset_path"])
        )
    elif ds_cfg.get("dataset_path"):
        ds_cfg["dataset_path"] = _find_staged_parquet_dir(
            Path(str(ds_cfg["dataset_path"])).name, str(ds_cfg["dataset_path"])
        )

    # Stage SoundFonts or oneshot HDF5 onto local $SLURM_TMPDIR to avoid Lustre I/O bottlenecks
    synth_cfg = merged.get("synthetiser")
    if isinstance(synth_cfg, dict):
        backend = synth_cfg.get("backend", "oneshot")
        if backend == "soundfont":
            sf_path = synth_cfg.get("soundfont_path")
            if sf_path:
                synth_cfg["soundfont_path"] = _stage_soundfonts_to_tmpdir(str(sf_path))
        elif backend == "oneshot":
            oneshot_path = synth_cfg.get("oneshot_path")
            sample_rate = int(merged.get("shared", {}).get("sample_rate", 24000))
            if oneshot_path:
                synth_cfg["oneshot_path"] = _stage_oneshot_hdf5_to_tmpdir(
                    str(oneshot_path), sample_rate
                )

    return merged


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        level=logging.INFO,
    )
    merged_cfg = build_merged_config(sys.argv[1:])
    logger.info(
        "Resolved ADT_STR training config: run_name=%s dataset_path=%s batch_size=%s max_steps=%s output_dir=%s",
        merged_cfg.get("experiment", {}).get("run_name"),
        merged_cfg.get("TrainDatasetConfig", {}).get("dataset_path"),
        merged_cfg.get("training", {}).get("batch_size"),
        merged_cfg.get("training", {}).get("max_steps", -1),
        merged_cfg.get("logging", {}).get("output_dir"),
    )
    train(merged_cfg)


if __name__ == "__main__":
    main()
