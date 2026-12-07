import os
import random
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tinysoundfont
import torch
from pedalboard import Compressor, Limiter, Pedalboard, Reverb

def draw_from_normal_distribution(
    std: float, mean: float, high_bound: float, low_bound: float
) -> float:
    return torch.clamp(
        torch.clamp(torch.randn(1) * std + mean, -1.0, 1.0).abs() * high_bound,
        low_bound,
        high_bound,
    ).item()

DRUM_CHANNEL = 9  # 0-indexed MIDI channel 10
DRUM_BANK = 128


@dataclass
class SynthSoundFontConfig:
    input_sec: float
    time_res: float
    win_length: int
    sample_rate: int
    soundfont_path: str
    use_fx_prob: float = 0.0
    use_reverb_prob: float = 0.5
    use_compression_prob: float = 0.5
    use_limiter_prob: float = 0.5
    max_cached_soundfonts: int = 16
    gain_db: float = 0.0
    normalize: bool = True
    scale_by_max_velocity: bool = True
    exclude_preset_keywords: List[str] = field(
        default_factory=lambda: ["sfx", "orchestra", "orch", "marching"]
    )
    max_voices: int = 256
    uniform_by_soundfont: bool = True
    ADTOF_mapping: bool = False


def discover_drum_kits(
    soundfont_path: str,
    exclude_preset_keywords: Optional[List[str]] = None,
    sample_rate: int = 24000,
) -> List[Tuple[str, int, str]]:
    """Return list of (sf2_path, preset_num, preset_name) for valid bank-128 drum kits."""
    p = Path(soundfont_path)
    if p.is_file():
        sf2_files = [str(p)]
    elif p.is_dir():
        sf2_files = sorted(
            str(f)
            for f in p.iterdir()
            if f.is_file() and f.suffix.lower() in {".sf2", ".sf3"} and not f.name.startswith("._")
        )
    else:
        raise FileNotFoundError(f"soundfont_path not found: {soundfont_path}")

    if not sf2_files:
        raise RuntimeError(f"No .sf2/.sf3 files found in {soundfont_path}")

    exclude_kw = [kw.lower() for kw in (exclude_preset_keywords or [])]
    kits: List[Tuple[str, int, str]] = []

    for sf_file in sf2_files:
        synth = tinysoundfont.Synth(samplerate=sample_rate)
        sfid = synth.sfload(sf_file)
        file_kits: List[Tuple[str, int, str]] = []
        for preset in range(128):
            name = synth.sfpreset_name(sfid, DRUM_BANK, preset)
            if name is None:
                continue
            low = name.lower()
            if any(kw in low for kw in exclude_kw):
                continue
            file_kits.append((sf_file, preset, name))
        # Fallback: if everything was filtered out, keep bank-128 preset 0 if present
        if not file_kits:
            name0 = synth.sfpreset_name(sfid, DRUM_BANK, 0)
            if name0 is not None:
                file_kits.append((sf_file, 0, name0))
        kits.extend(file_kits)
        synth.sfunload(sfid)

    if not kits:
        raise RuntimeError(f"No valid bank-128 drum presets found under {soundfont_path}")
    return kits


class SynthSoundFont:
    """On-the-fly drum synthesizer backed by TinySoundFont (.sf2/.sf3).

    Expects Standard GM MIDI drum notes `[onset, offset, pitch, velocity]`
    where `35 <= pitch <= 81`. Uses lazy per-process SoundFont loading with
    an LRU cache so it is safe with PyTorch DataLoader multiprocessing.
    """

    expects_standard_gm: bool = True

    def __init__(self, config: SynthSoundFontConfig):
        self.config = config
        self.sample_rate = config.sample_rate
        self.input_sec = config.input_sec
        self.kits: List[Tuple[str, int, str]] = discover_drum_kits(
            config.soundfont_path,
            exclude_preset_keywords=config.exclude_preset_keywords,
            sample_rate=self.sample_rate,
        )
        self.kits_by_sf: Dict[str, List[Tuple[str, int, str]]] = {}
        for item in self.kits:
            self.kits_by_sf.setdefault(item[0], []).append(item)
        self.soundfont_paths: List[str] = sorted(self.kits_by_sf.keys())
        # Lazy per-worker cache: sf_path -> (tinysoundfont.Synth, sfid)
        self._cache: "OrderedDict[str, Tuple[tinysoundfont.Synth, int]]" = OrderedDict()
        self._cache_pid: Optional[int] = None

    def _ensure_process_cache(self) -> None:
        pid = os.getpid()
        if self._cache_pid != pid:
            self._cache.clear()
            self._cache_pid = pid

    def _get_synth(self, sf_path: str) -> Tuple[tinysoundfont.Synth, int]:
        self._ensure_process_cache()
        if sf_path in self._cache:
            self._cache.move_to_end(sf_path)
            return self._cache[sf_path]

        synth = tinysoundfont.Synth(gain=self.config.gain_db, samplerate=self.sample_rate)
        sfid = synth.sfload(sf_path, max_voices=self.config.max_voices)
        self._cache[sf_path] = (synth, sfid)
        while len(self._cache) > self.config.max_cached_soundfonts:
            _, (old_synth, old_sfid) = self._cache.popitem(last=False)
            try:
                old_synth.sfunload(old_sfid)
            except Exception:
                pass
        return synth, sfid

    @staticmethod
    def _vel_to_vol(velocity: float, min_volume: float = 0.1, max_volume: float = 1.0, base: float = 6.0) -> float:
        if velocity <= 0:
            return 0.0
        velocity = float(min(max(velocity, 0.0), 127.0))
        norm = velocity / 127.0
        return min_volume + (max_volume - min_volume) * (base**norm - 1.0) / (base - 1.0)

    def _apply_fx(self, x: np.ndarray) -> np.ndarray:
        board = Pedalboard([])
        if random.random() < self.config.use_reverb_prob:
            wet_level = random.uniform(0.1, 0.4)
            board.append(
                Reverb(
                    room_size=random.uniform(0.2, 0.8),
                    damping=random.uniform(0.2, 0.8),
                    wet_level=wet_level,
                    dry_level=1.0 - wet_level,
                    width=random.uniform(0.6, 1.0),
                    freeze_mode=0.0,
                )
            )
        if random.random() < self.config.use_compression_prob:
            board.append(
                Compressor(
                    threshold_db=-draw_from_normal_distribution(std=0.15, mean=0.5, high_bound=10, low_bound=0),
                    ratio=draw_from_normal_distribution(std=0.15, mean=0.5, high_bound=10, low_bound=1.0),
                    attack_ms=draw_from_normal_distribution(std=0.05, mean=0.1, high_bound=1000, low_bound=0),
                    release_ms=draw_from_normal_distribution(std=0.15, mean=0.2, high_bound=1000, low_bound=0),
                )
            )
        if random.random() < self.config.use_limiter_prob:
            board.append(
                Limiter(
                    threshold_db=-draw_from_normal_distribution(std=0.2, mean=0.4, high_bound=3, low_bound=0)
                )
            )
        if len(board) == 0:
            return x
        y = board(x[:, None].astype(np.float32), sample_rate=self.sample_rate)[:, 0]
        return y

    def render_with_metadata(
        self,
        notes,
        kit: Optional[Tuple[str, int, str]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        total_samples = int(round(self.input_sec * self.sample_rate))
        if notes is None or len(notes) == 0:
            return torch.zeros(total_samples, dtype=torch.float32), {
                "sf2_name": "",
                "preset": -1,
                "preset_name": "silence",
                "used_fx": False,
                "num_notes": 0,
            }

        notes_np = notes.detach().cpu().numpy() if isinstance(notes, torch.Tensor) else np.asarray(notes, dtype=np.float32)

        if kit is None:
            if self.config.uniform_by_soundfont:
                chosen_sf = random.choice(self.soundfont_paths)
                sf_path, preset, preset_name = random.choice(self.kits_by_sf[chosen_sf])
            else:
                sf_path, preset, preset_name = random.choice(self.kits)
        else:
            sf_path, preset, preset_name = kit

        synth, sfid = self._get_synth(sf_path)
        synth.sounds_off(DRUM_CHANNEL)
        synth.program_select(DRUM_CHANNEL, sfid, 0, preset, is_drums=True)

        # Build sample-accurate MIDI event schedule: (sample_idx, order, is_on, pitch, velocity)
        # order=0 for noteoff, order=1 for noteon so re-triggered notes cleanly restart.
        events: List[Tuple[int, int, bool, int, int]] = []
        max_velocity = 0.0
        valid_count = 0
        for row in notes_np:
            onset, offset, pitch, velocity = float(row[0]), float(row[1]), int(round(float(row[2]))), int(round(float(row[3])))
            if pitch < 35 or pitch > 81:
                continue
            vel = max(1, min(127, velocity))
            max_velocity = max(max_velocity, float(vel))
            on_sample = max(0, int(round(onset * self.sample_rate)))
            if on_sample >= total_samples:
                continue
            off_sample = max(on_sample + 1, int(round(offset * self.sample_rate)))
            events.append((on_sample, 1, True, pitch, vel))
            # Let percussive drums/cymbals ring naturally (avoid cutting crash/ride tails at the
            # dummy 0.1s offset), while sending noteoff for potentially looped percussion (>= 71).
            if pitch >= 71 and off_sample < total_samples:
                events.append((off_sample, 0, False, pitch, 0))
            valid_count += 1

        if valid_count == 0:
            return torch.zeros(total_samples, dtype=torch.float32), {
                "sf2_name": Path(sf_path).name,
                "preset": preset,
                "preset_name": preset_name,
                "used_fx": False,
                "num_notes": 0,
            }

        events.sort(key=lambda e: (e[0], e[1]))

        # Render stereo interleaved float32 directly into one buffer
        bytes_per_frame = 2 * 4  # 2 channels * sizeof(float32)
        raw_buf = bytearray(total_samples * bytes_per_frame)
        view = memoryview(raw_buf)

        cur_sample = 0
        for ev_sample, _, is_on, pitch, vel in events:
            if ev_sample > cur_sample:
                delta = ev_sample - cur_sample
                start_b = cur_sample * bytes_per_frame
                end_b = ev_sample * bytes_per_frame
                synth.generate_simple(delta, buffer=view[start_b:end_b])
                cur_sample = ev_sample
            if is_on:
                synth.noteon(DRUM_CHANNEL, pitch, vel)
            else:
                synth.noteoff(DRUM_CHANNEL, pitch)

        if cur_sample < total_samples:
            delta = total_samples - cur_sample
            start_b = cur_sample * bytes_per_frame
            synth.generate_simple(delta, buffer=view[start_b:])

        synth.sounds_off(DRUM_CHANNEL)

        stereo = np.frombuffer(raw_buf, dtype=np.float32).reshape(total_samples, 2)
        wav = stereo.mean(axis=1).copy()

        used_fx = False
        if self.config.use_fx_prob > 0.0 and random.random() < self.config.use_fx_prob:
            wav = self._apply_fx(wav)
            used_fx = True

        wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)
        peak = float(np.max(np.abs(wav)))
        if peak > 1e-8 and self.config.normalize:
            wav = wav / peak
            if self.config.scale_by_max_velocity:
                wav = wav * self._vel_to_vol(max_velocity)

        return torch.from_numpy(wav.astype(np.float32)), {
            "sf2_name": Path(sf_path).name,
            "preset": preset,
            "preset_name": preset_name,
            "used_fx": used_fx,
            "num_notes": valid_count,
        }

    def __call__(self, notes, eval_rendering: bool = False) -> torch.Tensor:
        kit = self.kits[0] if eval_rendering else None
        wav, _ = self.render_with_metadata(notes, kit=kit)
        return wav
