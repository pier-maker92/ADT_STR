import gc
import inspect
import math
import os
import sys
import logging
from pathlib import Path
from typing import Any, Dict, Optional

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import wandb
import torch
import argparse
from transformers import Trainer, TrainerCallback, TrainingArguments

# Local imports
from model import ADTModel
from config import ADTModelConfig
from model import ComputeMelSpectrogram
from utils.utils import create_mask_plain
from modules.synthetiser import SynthDrum, SynthDrumConfig
from modules.midi_tokenizer import MidiTokenizer, MidiTokenizerConfig
from utils.config_utils import load_config_from_yaml, deep_merge_dicts
from data_modules.train_dataset import (
    LakhDataset,
    collate_fn,
    LakhDatasetConfig,
    TMIDTDataset,
    TMIDTDatasetConfig,
)


class ADTTrainer(Trainer):
    """Custom Trainer class for ADT model."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Compute the training loss for the ADT model."""
        model.train()
        device = next(model.parameters()).device

        # Extract inputs
        tokens = inputs["tokens"]  # [batch_size, seq_len]
        wavs = inputs["wavs"]  # [batch_size, wav_len]
        token_lengths = inputs["token_lengths"]

        # Move to model device (correct for single-GPU, DataParallel, and DDP)
        tokens = tokens.to(device)
        wavs = wavs.to(device)
        token_lengths = token_lengths.to(device)

        # Create target input and output for teacher forcing
        tgt_input = tokens[:, :-1]
        labels = tokens[:, 1:]

        # Padding mask only (causal mask is built inside model to avoid DataParallel splitting (T,T))
        tgt_seq_len = tgt_input.size(1)
        _, tgt_padding_mask = create_mask_plain(tgt_seq_len, token_lengths, device)

        # Forward pass
        loss = model(
            src=wavs,
            tgt=tgt_input,
            tgt_mask=None,
            tgt_padding_mask=tgt_padding_mask,
            labels=labels,
        )

        return (loss, None) if return_outputs else loss

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        """Override evaluate to handle validation properly."""
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if eval_dataset is None:
            return {}

        model = self.model
        model.eval()
        device = next(model.parameters()).device

        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in eval_dataset:
                # Extract batch data
                tokens = batch["tokens"].to(device)
                wavs = batch["wavs"].to(device)
                token_lengths = batch["token_lengths"].to(device)
                wav_lengths = batch["wav_lengths"].to(device)

                # Same as training: tgt_input = tokens[:, :-1], labels = tokens[:, 1:]
                tgt_input = tokens[:, :-1]
                labels = tokens[:, 1:]
                tgt_seq_len = tgt_input.size(1)
                _, tgt_padding_mask = create_mask_plain(
                    tgt_seq_len, token_lengths, device
                )

                # Forward pass
                loss = model(
                    src=wavs,
                    tgt=tgt_input,
                    tgt_mask=None,
                    tgt_padding_mask=tgt_padding_mask,
                    labels=labels,
                )

                total_loss += loss.item()
                num_batches += 1

                # Clean up tensors
                del (
                    tokens,
                    wavs,
                    token_lengths,
                    wav_lengths,
                    tgt_input,
                    labels,
                    tgt_padding_mask,
                    loss,
                )
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

        metrics = {f"{metric_key_prefix}_loss": avg_loss}
        self.log(metrics)

        return metrics


class GpuVramCallback(TrainerCallback):
    """Track and log real GPU VRAM allocation/reservation peaks."""

    def __init__(self, logger: logging.Logger):
        self.logger = logger

    @staticmethod
    def _vram_stats() -> Optional[Dict[str, float]]:
        if not torch.cuda.is_available():
            return None
        dev = torch.cuda.current_device()
        total = float(torch.cuda.get_device_properties(dev).total_memory)
        alloc = float(torch.cuda.memory_allocated(dev))
        res = float(torch.cuda.memory_reserved(dev))
        max_alloc = float(torch.cuda.max_memory_allocated(dev))
        max_res = float(torch.cuda.max_memory_reserved(dev))
        gb = 1024.0**3
        return {
            "vram_alloc_gb": round(alloc / gb, 3),
            "vram_res_gb": round(res / gb, 3),
            "vram_peak_alloc_gb": round(max_alloc / gb, 3),
            "vram_peak_res_gb": round(max_res / gb, 3),
            "vram_total_gb": round(total / gb, 3),
            "vram_peak_pct": round(100.0 * max_res / max(total, 1.0), 2),
        }

    def on_train_begin(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_log(self, args, state, control, logs=None, **kwargs):
        stats = self._vram_stats()
        if stats and logs is not None:
            logs.update(stats)

    def on_train_end(self, args, state, control, **kwargs):
        stats = self._vram_stats()
        if stats:
            self.logger.info(
                "[VRAM_SUMMARY] peak_allocated_gb=%.3f peak_reserved_gb=%.3f total_gb=%.3f peak_pct=%.2f batch_size=%s global_step=%s",
                stats["vram_peak_alloc_gb"],
                stats["vram_peak_res_gb"],
                stats["vram_total_gb"],
                stats["vram_peak_pct"],
                args.per_device_train_batch_size,
                state.global_step,
            )


class StopOnNaNCallback(TrainerCallback):
    """Stop training immediately if loss or grad_norm becomes NaN/Inf."""

    def __init__(self, logger: logging.Logger):
        self.logger = logger

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        for key in ("loss", "grad_norm"):
            if key not in logs:
                continue
            try:
                val = float(logs[key])
            except (TypeError, ValueError):
                continue
            if math.isnan(val) or math.isinf(val):
                self.logger.error(
                    "[STOP_ON_NAN] Detected non-finite %s=%s at global_step=%s; halting training.",
                    key,
                    logs[key],
                    state.global_step,
                )
                control.should_training_stop = True
                break


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Setup logging configuration."""
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=getattr(logging, log_level.upper()),
    )
    logger = logging.getLogger(__name__)
    return logger


def create_model(config: ADTModelConfig, device: torch.device) -> ADTModel:
    """Create and initialize the ADT model."""
    # Create the main model directly using HF PreTrainedModel config
    model = ADTModel(config=config)

    return model


def create_training_arguments(config: Dict[str, Any]) -> TrainingArguments:
    """Create TrainingArguments from config."""

    experiment_cfg = config.get("experiment", {})
    training_cfg = config.get("training", {})
    logging_cfg = config.get("logging", {})
    checkpoint_cfg = config.get("checkpoint", {})

    run_name = experiment_cfg.get("run_name", "default")
    output_dir = logging_cfg.get("output_dir", "./outputs")

    # Create output directory
    output_path = Path(output_dir) / run_name
    output_path.mkdir(parents=True, exist_ok=True)

    # Determine checkpoint path
    resume_from_checkpoint = None
    if checkpoint_cfg.get("resume_from_checkpoint"):
        resume_from_checkpoint = checkpoint_cfg.get("resume_from_checkpoint")
    elif checkpoint_cfg.get("auto_resume"):
        # Find latest checkpoint
        checkpoint_dir = output_path
        if checkpoint_dir.exists():
            checkpoint_pattern = "checkpoint-epoch-*-step-*"
            checkpoints = list(checkpoint_dir.glob(checkpoint_pattern))
            if checkpoints:
                latest_checkpoint = max(checkpoints, key=lambda p: p.stat().st_mtime)
                resume_from_checkpoint = str(latest_checkpoint)

    def _positive_min_learning_rate(cfg) -> Optional[float]:
        """Floor LR for cosine annealing; None means use default cosine decay toward ~0."""
        raw = cfg.get("min_learning_rate")
        if raw is None:
            return None
        m = float(raw)
        if m <= 0:
            return None
        return m

    def _resolve_lr_scheduler_type(cfg):
        lr_type = cfg.get("lr_scheduler_type", "cosine")
        min_lr = _positive_min_learning_rate(cfg)
        # cosine_warmup_with_min_lr: stesso decay cosine fra LR iniziale e min_lr, ma l'ultimo
        # training step coincide con min_lr (a differenza di cosine_with_min_lr in HF).
        if lr_type == "cosine" and min_lr is not None:
            return "cosine_warmup_with_min_lr"
        return lr_type

    def _get_lr_scheduler_kwargs(cfg):
        lr_type = cfg.get("lr_scheduler_type", "cosine")
        min_lr = _positive_min_learning_rate(cfg)
        if lr_type == "cosine" and min_lr is not None:
            return {"min_lr": min_lr}
        return None

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    warmup_val = training_cfg.get("warmup_ratio")
    warmup_kwargs = {}
    if warmup_val is not None:
        if "warmup_ratio" in ta_params:
            warmup_kwargs["warmup_ratio"] = warmup_val
        elif "warmup_steps" in ta_params:
            warmup_kwargs["warmup_steps"] = warmup_val

    # FIXME just pass **training_cfg to the TrainingArguments
    training_args = TrainingArguments(
        output_dir=str(output_path),
        num_train_epochs=training_cfg.get("num_epochs"),
        max_steps=training_cfg.get("max_steps", -1),
        per_device_train_batch_size=training_cfg.get("batch_size"),
        per_device_eval_batch_size=training_cfg.get("batch_size"),
        learning_rate=float(training_cfg.get("learning_rate")),
        weight_decay=float(training_cfg.get("weight_decay")),
        **warmup_kwargs,
        logging_steps=logging_cfg.get("logging_steps"),
        save_steps=logging_cfg.get("save_every_n_steps"),
        save_strategy="steps" if logging_cfg.get("save_every_n_steps") else "epoch",
        eval_strategy=training_cfg.get("eval_strategy"),
        eval_steps=logging_cfg.get("eval_every_n_steps"),
        save_total_limit=checkpoint_cfg.get("max_checkpoints"),
        fp16=training_cfg.get("mixed_precision") == "fp16",
        bf16=training_cfg.get("mixed_precision") == "bf16",
        dataloader_num_workers=min(
            os.cpu_count(), training_cfg.get("max_dataloader_num_workers")
        ),
        dataloader_pin_memory=True,
        gradient_accumulation_steps=training_cfg.get("gradient_accumulation_steps"),
        gradient_checkpointing=False,
        max_grad_norm=float(training_cfg.get("max_grad_norm")),
        optim=training_cfg.get("optim"),
        lr_scheduler_type=_resolve_lr_scheduler_type(training_cfg),
        lr_scheduler_kwargs=_get_lr_scheduler_kwargs(training_cfg),
        report_to="wandb" if experiment_cfg.get("use_wandb") else "none",
        run_name=run_name,
        seed=experiment_cfg.get("seed"),
        resume_from_checkpoint=resume_from_checkpoint,
    )
    return training_args


def train(config: Dict[str, Any]):
    """Main training function using Transformers Trainer."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Setup logging
    logger = setup_logging(config.get("logging", {}).get("log_level", "INFO"))

    # Initialize wandb if requested
    use_wandb = bool(config.get("experiment", {}).get("use_wandb"))
    if use_wandb:
        wandb.init(
            project=config.get("experiment").get("project_name"),
            config=config,
            name=config.get("experiment").get("run_name"),
        )

    # config
    config_tokenizer = config["tokenizer"]
    config_dataset = config["TrainDatasetConfig"]
    config_dataset.update(config["shared"])

    if config_dataset["dataset_name"] == "Lakh":
        config_synthetiser = config.get("synthetiser", None)
        assert (
            config_synthetiser is not None
        ), "Synthetiser is required for Lakh dataset"
        config_synthetiser = dict(config_synthetiser)
        backend = config_synthetiser.pop("backend", "oneshot")
        config_synthetiser["ADTOF_mapping"] = config_tokenizer["ADTOF_mapping"]
        config_synthetiser.update(config["shared"])
        if backend == "soundfont":
            from modules.soundfont_synthetiser import (
                SynthSoundFont,
                SynthSoundFontConfig,
            )

            synthetiser = SynthSoundFont(SynthSoundFontConfig(**config_synthetiser))
        elif backend == "oneshot":
            synthetiser = SynthDrum(SynthDrumConfig(**config_synthetiser))
        else:
            raise ValueError(f"Unsupported synthetiser backend: {backend}")
    else:
        config_synthetiser = None
    # load modules
    tokenizer = MidiTokenizer(MidiTokenizerConfig(**config_tokenizer))
    if config_dataset["dataset_name"] == "Lakh":
        dataset = LakhDataset(
            LakhDatasetConfig(**config_dataset), tokenizer, synthetiser
        )
    elif config_dataset["dataset_name"] == "TMIDT":
        dataset = TMIDTDataset(TMIDTDatasetConfig(**config_dataset), tokenizer)
    else:
        raise ValueError(f"Dataset name {config_dataset['dataset_name']} not supported")

    logger.info("Creating model...")
    model_section = config.get("model")
    model_section["enc_lr"] = config.get("training").get("learning_rate")
    model_section["dec_lr"] = config.get("training").get("learning_rate")
    model_section.update(config.get("shared"))
    model_config = ADTModelConfig(**model_section)
    model = create_model(model_config, device)

    # Create training arguments
    logger.info("Creating training arguments...")
    training_args = create_training_arguments(config)

    # Create trainer (multi-GPU: use "accelerate launch train.py config.yaml" or set CUDA_VISIBLE_DEVICES)
    logger.info("Creating trainer...")
    trainer = ADTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=None,
        data_collator=collate_fn,
        callbacks=[GpuVramCallback(logger), StopOnNaNCallback(logger)],
    )

    # Start training
    logger.info("Starting training...")
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)

    # Save final model
    logger.info("Saving final model...")
    trainer.save_model()

    logger.info("Training completed!")

    if use_wandb:
        wandb.finish()


def _substitute_env_vars(content: str) -> str:
    """Substitute environment variables in config."""
    import re

    def replace(match):
        var_name = match.group(1)
        return os.getenv(var_name, match.group(0))

    content = re.sub(r"\$\{oc\.env:([^}]+)\}", replace, content)
    content = re.sub(r"\$\{([^}]+)\}", replace, content)
    return content


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str)
    args = parser.parse_args()
    default_config_path = Path(__file__).parent / "configs" / "config_default.yaml"
    # config
    cfg = load_config_from_yaml(default_config_path)
    experiment_cfg = load_config_from_yaml(args.config)
    merged_cfg = deep_merge_dicts(cfg, experiment_cfg)

    train(merged_cfg)
