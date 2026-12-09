# ADT_STR

- [Demo page](https://devsupplementary.github.io/2026ADTsupplementaryMaterial/)
- [Curated seed sample](https://drive.google.com/file/d/1mRiFN8aKFEkKtPxThJrTTjrWm0ZY8-OG/view?usp=sharing)
- [Hugging Face Model Card](https://huggingface.co/Pierfrancesco/adt-str)

Version: `v1.1.0`

## [Update 12/8/2026]

### Confronting DTD-Only Scenario

This update provides a correction with respect to the preprint, where the CRNN baseline numbers from Mickaël Zehren, Marco Alunno, and Paolo Bientinesi, *"ADTOF: A Large Dataset of Non-Synthetic Music for Automatic Drum Transcription,"* in *ISMIR 2021*, pp. 818–824, were originally cited from the **DTM** (Drum Transcription of Mixed music) setting. Here, we evaluate all three CRNN models from Zehren et al. (2021)—`ENST/MDB/RBMA` (in-domain real training), `TMIDT` (synthetic pre-training + in-domain fine-tuning), and `ADTOF` (out-of-domain training on crowdsourced real recordings)—directly in the **same DTD-only** (Drum Transcription of Drum-only recordings) scenario on both **MDB Drums** and **ENST Drums** (3-fold cross-validation, 50 ms onset tolerance), compared against our `ADT_STR` models trained exclusively on synthetic audio (`Lakh + CROSS`, $\tau \in \{0.4, 0.6, 0.8\}$) under the paper's 8-class evaluation protocol.

![DTD 8-Class F1 comparison between ADT_STR (CROSS) and Zehren et al. (2021) CRNN models](assets/dtd_8class_adtof2021_comparison.png)

#### MDB Drums — DTD Scenario (8-Class F1)

| Model | Training Regime | All | BD | SD | TT | HH | CY+RD |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Lakh + CROSS` ($\tau = 0.4$) | Synthetic only (OOD) | 0.75 | 0.91 | 0.84 | 0.64 | 0.72 | **0.58** |
| `Lakh + CROSS` ($\tau = 0.6$) | Synthetic only (OOD) | 0.74 | 0.91 | 0.83 | **0.67** | 0.63 | 0.54 |
| `Lakh + CROSS` ($\tau = 0.8$) | Synthetic only (OOD) | **0.78** | 0.92 | **0.85** | 0.63 | 0.73 | 0.52 |
| CRNN `ENST/MDB/RBMA` (Zehren et al., 2021) | Real (in-domain) | 0.77 | 0.91 | 0.83 | 0.19 | 0.71 | 0.54 |
| CRNN `TMIDT` (Zehren et al., 2021) | Synth + real FT (in-domain) | **0.78** | **0.94** | 0.79 | 0.45 | **0.75** | 0.57 |
| CRNN `ADTOF` (Zehren et al., 2021) | Real crowdsourced (OOD) | 0.71 | 0.91 | 0.78 | 0.27 | 0.68 | 0.40 |

#### ENST Drums — DTD Scenario (8-Class F1)

| Model | Training Regime | All | BD | SD | TT | HH | CY+RD |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Lakh + CROSS` ($\tau = 0.4$) | Synthetic only (OOD) | 0.69 | 0.83 | 0.75 | 0.55 | 0.68 | **0.66** |
| `Lakh + CROSS` ($\tau = 0.6$) | Synthetic only (OOD) | 0.70 | **0.86** | 0.76 | 0.57 | 0.63 | **0.66** |
| `Lakh + CROSS` ($\tau = 0.8$) | Synthetic only (OOD) | **0.73** | 0.85 | **0.80** | **0.58** | 0.71 | 0.54 |
| CRNN `ENST/MDB/RBMA` (Zehren et al., 2021) | Real (in-domain) | **0.73** | 0.83 | 0.75 | 0.30 | **0.76** | 0.29 |
| CRNN `TMIDT` (Zehren et al., 2021) | Synth + real FT (in-domain) | 0.70 | 0.67 | 0.76 | 0.53 | 0.75 | 0.55 |
| CRNN `ADTOF` (Zehren et al., 2021) | Real crowdsourced (OOD) | 0.62 | 0.68 | 0.68 | 0.50 | 0.66 | 0.27 |

*Tied highest F1 scores (at two decimal places) are highlighted in **bold**. Isolating the strictly out-of-domain comparison (`Lakh + CROSS` vs. CRNN `ADTOF`), `CROSS` systematically outperforms `ADTOF` across every instrument class and global F1 on both benchmarks, while matching or remaining competitive with the in-domain baselines despite using exclusively synthetic training data.*

#### Comparison vs. ADTOF 2023 (`Frame_RNN`, Zehren et al., *Signals* 2023)

We additionally evaluate the more recent `Frame_RNN` model from Mickaël Zehren, Marco Alunno, and Paolo Bientinesi, *"High-Quality and Reproducible Automatic Drum Transcription from Crowdsourced Data,"* *Signals*, vol. 4, no. 4, pp. 768–787, 2023 (trained on ~359 hours of real crowdsourced music, `ADTOF-All`), under the exact same **DTD-only 8-class evaluation protocol** on MDB Drums and ENST Drums.

![DTD 8-Class F1 comparison between ADT_STR (CROSS) and ADTOF 2023 Frame_RNN](assets/dtd_8class_adtof2023_comparison.png)

##### MDB Drums — CROSS vs. ADTOF 2023 (8-Class F1)

| Model | Training Regime | All | BD | SD | TT | HH | CY+RD |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Lakh + CROSS` ($\tau = 0.4$) | Synthetic only (OOD) | 0.75 | 0.91 | 0.84 | 0.64 | 0.72 | 0.58 |
| `Lakh + CROSS` ($\tau = 0.6$) | Synthetic only (OOD) | 0.74 | 0.91 | 0.83 | **0.67** | 0.63 | 0.54 |
| `Lakh + CROSS` ($\tau = 0.8$) | Synthetic only (OOD) | 0.78 | 0.92 | **0.85** | 0.63 | 0.73 | 0.52 |
| `ADTOF 2023` (`Frame_RNN`, Zehren et al., 2023) | Real crowdsourced (~359 h, OOD) | **0.81** | **0.93** | 0.80 | 0.33 | **0.77** | **0.76** |

##### ENST Drums — CROSS vs. ADTOF 2023 (8-Class F1)

| Model | Training Regime | All | BD | SD | TT | HH | CY+RD |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Lakh + CROSS` ($\tau = 0.4$) | Synthetic only (OOD) | 0.69 | 0.83 | 0.75 | 0.55 | 0.68 | 0.66 |
| `Lakh + CROSS` ($\tau = 0.6$) | Synthetic only (OOD) | 0.70 | **0.86** | 0.76 | 0.57 | 0.63 | 0.66 |
| `Lakh + CROSS` ($\tau = 0.8$) | Synthetic only (OOD) | 0.73 | 0.85 | **0.80** | **0.58** | 0.71 | 0.54 |
| `ADTOF 2023` (`Frame_RNN`, Zehren et al., 2023) | Real crowdsourced (~359 h, OOD) | **0.77** | **0.86** | 0.79 | 0.35 | **0.77** | **0.67** |

*Despite being trained solely on synthetic audio, `Lakh + CROSS` remains within 3–4 percentage points of `ADTOF 2023` on global F1 (0.78 vs. 0.81 on MDB; 0.73 vs. 0.77 on ENST), matches it on ENST BD (0.86), outperforms it on snare drum across both datasets (0.85 vs. 0.80 on MDB; 0.80 vs. 0.79 on ENST), and surpasses it by a wide margin on toms (+34 pp on MDB; +23 pp on ENST).*

### Validation: CROSS Synthetic Audio Engine

To decouple the contribution of the CROSS one-shot synthesis engine from the Lakh MIDI distribution, we trained the **same** `ADT_STR` Transformer architecture for the same 1-epoch budget on the **exact same Lakh MIDI dataset** (`lakh_matched`: 38,779 unique tracks / 10,578,834 non-empty 2.56 s segments), replacing only the audio synthesis backend with **on-the-fly SoundFont synthesis**.

#### SoundFonts and On-the-Fly Synthesis Setup

We collected **5 widely-used, publicly available General MIDI SoundFonts** requiring no manual preprocessing, exposing **87 bank-128 drum kit presets** after excluding non-drum-kit presets (`sfx`, `orchestra`, `orch`, `marching`):

| SoundFont | Valid Bank-128 Drum Kits |
| --- | :---: |
| `Arachno_v1.0.sf2` | 9 |
| `FluidR3_GM.sf2` | 30 |
| `GeneralUser-GS.sf2` | 11 |
| `MuseScore_General.sf2` | 30 |
| `TimGM6mb.sf2` | 7 |
| **Total** | **87** |

During training (`modules/soundfont_synthetiser.py`), each 2.56 s MIDI segment is synthesized **on-the-fly** at 24 kHz using `TinySoundFont`:

1. **Random SoundFont & Kit Selection:** A SoundFont is sampled uniformly at random (`uniform_by_soundfont = true`), followed by uniform random selection of one of its valid bank-128 drum kit presets.
2. **Sample-Accurate GM Rendering:** Raw Standard GM drum pitches (35–81) are scheduled sample-accurately on MIDI channel 10 (bank 128) with velocities synchronized to the target tokens (including random velocity augmentation with $p = 0.5$). Drums and cymbals ring naturally, while potentially looped percussion ($\text{pitch} \ge 71$) receives explicit note-off events.
3. **Matched Post-Processing:** Stereo output is downmixed to mono, processed through the exact same stochastic `Pedalboard` FX chain used for CROSS (`use_fx_prob = 0.3`, with reverb, compressor, and limiter each applied independently with $p = 0.5$), peak-normalized, and scaled by the max-velocity gain curve.

![8-Class F1 comparison between CROSS one-shot synthesis and SoundFont synthesis on identical Lakh MIDI](assets/cross_vs_soundfont_8class.png)

#### MDB Drums — CROSS vs. SoundFont on Identical Lakh MIDI (8-Class F1)

| Model | Synthesis Backend | All | BD | SD | TT | HH | CY+RD |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Lakh + CROSS` ($\tau = 0.4$) | CROSS one-shot (on-the-fly) | 0.75 | 0.91 | 0.84 | 0.64 | 0.72 | **0.58** |
| `Lakh + CROSS` ($\tau = 0.6$) | CROSS one-shot (on-the-fly) | 0.74 | 0.91 | 0.83 | **0.67** | 0.63 | 0.54 |
| `Lakh + CROSS` ($\tau = 0.8$) | CROSS one-shot (on-the-fly) | **0.78** | **0.92** | **0.85** | 0.63 | **0.73** | 0.52 |
| `Lakh + SoundFont` | 5 SoundFonts / 87 kits (on-the-fly) | 0.61 | 0.88 | 0.71 | 0.19 | 0.71 | 0.37 |

#### ENST Drums — CROSS vs. SoundFont on Identical Lakh MIDI (8-Class F1)

| Model | Synthesis Backend | All | BD | SD | TT | HH | CY+RD |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Lakh + CROSS` ($\tau = 0.4$) | CROSS one-shot (on-the-fly) | 0.69 | 0.83 | 0.75 | 0.55 | 0.68 | **0.66** |
| `Lakh + CROSS` ($\tau = 0.6$) | CROSS one-shot (on-the-fly) | 0.70 | **0.86** | 0.76 | 0.57 | 0.63 | **0.66** |
| `Lakh + CROSS` ($\tau = 0.8$) | CROSS one-shot (on-the-fly) | **0.73** | 0.85 | **0.80** | **0.58** | **0.71** | 0.54 |
| `Lakh + SoundFont` | 5 SoundFonts / 87 kits (on-the-fly) | 0.51 | 0.63 | 0.62 | 0.25 | 0.65 | 0.34 |

Across both MDB and ENST, holding the MIDI corpus, model architecture, training budget, and post-processing identical, CROSS consistently outperforms SoundFont synthesis on every single instrument class and global F1 (+17 pp on MDB, +22 pp on ENST).

## Overview

ADT_STR is an automatic drum transcription model. Given an input audio file, the
model predicts a drum MIDI sequence containing note onsets, pitches, and
velocities.

The repository provides:

- Transformer-based drum transcription model code with decoder KV caching (~4x faster autoregressive inference on Apple Silicon MPS).
- Checkpoint-based inference with per-checkpoint JSON configuration.
- Training scripts based on Hugging Face `Trainer`.
- Evaluation utilities for drum transcription benchmarks.

Available local checkpoints:

| Checkpoint | Weight file | Configuration |
| --- | --- | --- |
| `setting-tau-0.4` | `checkpoints/setting-tau-0.4/model.safetensors` | `checkpoints/setting-tau-0.4/config.json` |
| `setting-tau-0.6` | `checkpoints/setting-tau-0.6/model.safetensors` | `checkpoints/setting-tau-0.6/config.json` |
| `setting-tau-0.8` | `checkpoints/setting-tau-0.8/model.safetensor` | `checkpoints/setting-tau-0.8/config.json` |

Each checkpoint directory contains the model weights and the JSON configuration
needed for inference. The default audio configuration uses 24 kHz audio and
2.56-second chunks.

## Install

This project is configured with `pyproject.toml` and can be installed with
`uv`.

Create a clean environment:

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r pyproject.toml
```

The core inference dependencies include PyTorch, TorchAudio, TorchCodec,
Transformers, SafeTensors, OmegaConf, PrettyMIDI, NumPy, and tqdm.

## Inference

### Hugging Face

Use the Hugging Face Hub repo as a self-contained inference bundle:

```python
from huggingface_hub import snapshot_download
import sys

repo_dir = snapshot_download("your-username/adt-str")
sys.path.insert(0, repo_dir)

from adt_transcriber import ADTTranscriber

transcriber = ADTTranscriber.from_pretrained(repo_dir, variant="setting-tau-0.8")
midi_path = transcriber.transcribe("path/to/audio.wav", output_dir="outputs")
transcriber.play(midi_path, output_path="outputs/preview.wav")
```

`transcribe` also accepts a list of audio paths:

```python
midi_paths = transcriber.transcribe(
    ["path/to/audio_1.wav", "path/to/audio_2.wav"],
    output_dir="outputs",
)
```

or a padded tensor batch:

```python
midi_paths = transcriber.transcribe(
    padded_audio_batch,
    sample_rate=24000,
    lengths=valid_lengths,
    output_dir="outputs",
)
```

Use `variant="setting-tau-0.4"`, `variant="setting-tau-0.6"`, or
`variant="setting-tau-0.8"` to select a checkpoint.

### Local checkpoint

Run inference by passing a checkpoint name and an input audio file:

```bash
python inference --checkpoint setting-tau-0.8 --input path/to/audio.wav
```

The checkpoint can be either:

- a local checkpoint name under `checkpoints/`, for example `setting-tau-0.8`
- a direct path to a checkpoint directory

Example with an explicit output directory:

```bash
python inference \
  --checkpoint setting-tau-0.8 \
  --input path/to/audio.wav \
  --output_path outputs/inference_tau08
```

The script writes a MIDI file named after the input audio stem:

```text
outputs/inference_tau08/audio.mid
```

You can select another checkpoint by changing the checkpoint name:

```bash
python inference --checkpoint setting-tau-0.4 --input path/to/audio.wav
python inference --checkpoint setting-tau-0.6 --input path/to/audio.wav
python inference --checkpoint setting-tau-0.8 --input path/to/audio.wav
```

The inference script reads the model architecture, tokenizer settings, audio
settings, and decoding parameters from:

```text
checkpoints/<checkpoint-name>/config.json
```

Transformer decoder **KV caching** is enabled by default (`use_kv_cache: true`),
providing **~4x faster inference on Apple Silicon MPS** (measured `3.2x–4.5x` on
full-track transcription, and even higher on long sequences). Pass `--no_kv_cache`
(or `use_kv_cache=False` in `ADTTranscriber.transcribe`) to disable it.

Legacy YAML-based inference is still supported:

```bash
python inference.py path/to/audio.wav configs/model_inference.yaml
```

## Train

Training uses `train.py` and YAML experiment configurations under
`configs/train/`.

Single-process training:

```bash
python train.py configs/train/setting-tau-0.8.yaml
```

Distributed or multi-GPU training with Accelerate:

```bash
accelerate launch train.py configs/train/setting-tau-0.8.yaml
```

Training configuration files define:

- model architecture parameters
- dataset paths
- tokenizer settings
- audio settings
- optimizer and scheduler settings
- checkpoint/output directories

The available tau training configurations are:

```text
configs/train/setting-tau-0.4.yaml
configs/train/setting-tau-0.6.yaml
configs/train/setting-tau-0.8.yaml
```

After training, place the exported weights and a matching `config.json` in a
checkpoint directory:

```text
checkpoints/<checkpoint-name>/
  config.json
  model.safetensors
```

The checkpoint can then be used directly with:

```bash
python inference --checkpoint <checkpoint-name> --input path/to/audio.wav
```

## MIDI Key to GM-Percussion Mapping

We consolidate the original 47 percussion notes into 26 distinct
instrument classes by merging acoustically equivalent instruments, such as
those that differ only by slight intonation variations (e.g. Crash Cymbal
and Crash Cymbal 2, Mute Cuica and Open Cuica). This mapping simplifies the classification
task while retaining the essential percussive elements required for detailed
transcription.

![MIDI Key to GM-Percussion Mapping](assets/MidiMapping.png)

## Results

The figure below reports F1 scores on ENST and MDB across the full drum
instrument vocabulary.

![F1 scores across the full drum vocabulary](assets/f1_scores_bars_full_vocab.png)

Evaluations were computed with the
[mir_eval](https://mir-eval.readthedocs.io/latest/) package using a 50 ms
tolerance window.

The tau checkpoints correspond to different training settings:

- `setting-tau-0.4`
- `setting-tau-0.6`
- `setting-tau-0.8`

In the reported aggregate scores, `setting-tau-0.8` gives the strongest overall
performance on both ENST and MDB.

### Confusion matrices

The confusion matrices below report class-level transcription behavior for each
tau checkpoint on ENST and MDB.

| Checkpoint | ENST | MDB |
| --- | --- | --- |
| `setting-tau-0.4` | ![ENST confusion matrix for tau 0.4](assets/confusion_matrix_ENST_tau_0.4.png) | ![MDB confusion matrix for tau 0.4](assets/confusion_matrix_MDB_tau_0.4.png) |
| `setting-tau-0.6` | ![ENST confusion matrix for tau 0.6](assets/confusion_matrix_ENST_tau_0.6.png) | ![MDB confusion matrix for tau 0.6](assets/confusion_matrix_MDB_tau_0.6.png) |
| `setting-tau-0.8` | ![ENST confusion matrix for tau 0.8](assets/confusion_matrix_ENST_tau_0.8.png) | ![MDB confusion matrix for tau 0.8](assets/confusion_matrix_MDB_tau_0.8.png) |

## Versioning

This repository uses semantic versioning. The current release is `v1.1.0`.

- `v1.1.0`: Added Transformer decoder KV caching (enabled by default; ~4x faster inference on Apple Silicon MPS).
- `v1.0.0`: Initial release.

## License

This work is licensed under the
[Creative Commons Attribution-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-sa/4.0/).
