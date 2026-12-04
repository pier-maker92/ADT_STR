"""Entrypoint for Narval/Slurm `$SCRATCH/scripts/run_eval.sh`.

Accepts `--checkpoint`, `--config` / `--settings`, `--output_dir`, `--dataset_path`,
and sweep flags emitted by `run_eval.sh`, auto-resolves datasets staged in
`$SLURM_TMPDIR/datasets`, and executes `eval.inference`.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval import inference
from utils.config_utils import deep_merge_dicts, load_config_from_yaml

logger = logging.getLogger("run_eval_job")


def _resolve_eval_config(config_arg: str) -> Path:
    candidates = [
        Path(config_arg),
        REPO_ROOT / config_arg,
        REPO_ROOT / "configs" / "eval" / f"{config_arg}.yaml",
        REPO_ROOT / "configs" / "eval" / config_arg,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Could not resolve eval config '{config_arg}'. Tried: {[str(c) for c in candidates]}"
    )


def _find_staged_eval_parquet(dataset_name: str, configured_path: str) -> str:
    slurm_tmpdir = os.environ.get("SLURM_TMPDIR", "").strip()
    if not slurm_tmpdir:
        return configured_path
    base = Path(slurm_tmpdir) / "datasets"
    if not base.is_dir():
        return configured_path
    # Prefer matching dataset_name subfolder, then any parquet under $SLURM_TMPDIR/datasets
    for search_root in [base / dataset_name, base]:
        if search_root.is_dir():
            parquets = sorted(search_root.rglob("*.parquet"))
            if parquets:
                chosen = str(parquets[0]) if len(parquets) == 1 else str(parquets[0].parent)
                logger.info("Using staged eval dataset on SLURM_TMPDIR: %s", chosen)
                return chosen
    return configured_path


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        level=logging.INFO,
    )
    parser = argparse.ArgumentParser(description="Narval run_eval.sh wrapper for ADT_STR")
    parser.add_argument(
        "--config",
        "--settings",
        dest="config",
        type=str,
        required=True,
        help="Eval config path or name under configs/eval/ (e.g. ENSTinference, MDBinference)",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint directory path")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for metrics and CSVs")
    parser.add_argument("--dataset_path", type=str, default=None, help="Override EvalDatasetConfig.dataset_path")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--beam_size", type=int, default=None)
    parser.add_argument("--use_beam_search", type=str, default=None)
    parser.add_argument("--adtof_mapping", type=str, default=None)
    parser.add_argument("-e", "--exclude_ref_empty", action="store_true")
    parser.add_argument("--no_kv_cache", action="store_true")
    args = parser.parse_args()

    default_cfg_path = REPO_ROOT / "configs" / "config_default.yaml"
    eval_cfg_path = _resolve_eval_config(args.config)
    merged_cfg = deep_merge_dicts(
        load_config_from_yaml(default_cfg_path),
        load_config_from_yaml(eval_cfg_path),
    )

    inf = merged_cfg.setdefault("inference", {})
    if args.checkpoint:
        inf["checkpoint_path"] = args.checkpoint
    if args.output_dir:
        inf["output_path"] = args.output_dir
    if args.batch_size is not None:
        inf["batch_size"] = args.batch_size
    if args.max_length is not None:
        inf["max_length"] = args.max_length
    if args.beam_size is not None:
        inf["beam_size"] = args.beam_size
    if args.use_beam_search is not None:
        inf["use_beam_search"] = args.use_beam_search.lower() in ("1", "true", "yes")
    if args.adtof_mapping is not None:
        merged_cfg.setdefault("tokenizer", {})["ADTOF_mapping"] = args.adtof_mapping.lower() in (
            "1",
            "true",
            "yes",
        )

    ds_cfg = merged_cfg.setdefault("EvalDatasetConfig", {})
    if args.dataset_path:
        ds_cfg["dataset_path"] = args.dataset_path
    elif ds_cfg.get("dataset_path") and not Path(ds_cfg["dataset_path"]).exists():
        ds_cfg["dataset_path"] = _find_staged_eval_parquet(
            str(ds_cfg.get("dataset_name", "")), str(ds_cfg["dataset_path"])
        )

    out_path = inf.get("output_path")
    if out_path:
        Path(out_path).mkdir(parents=True, exist_ok=True)

    logger.info(
        "Running ADT_STR eval: config=%s checkpoint=%s dataset=%s output=%s",
        eval_cfg_path,
        inf.get("checkpoint_path"),
        ds_cfg.get("dataset_path"),
        out_path,
    )
    inference(
        merged_cfg,
        exclude_ref_empty=args.exclude_ref_empty,
        use_kv_cache=False if args.no_kv_cache else None,
    )


if __name__ == "__main__":
    main()
