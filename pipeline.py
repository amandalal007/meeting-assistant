#!/usr/bin/env python3
"""
pipeline.py — speech detection (silero-vad) + faster-whisper, event-driven.

Flow: read 100ms chunks from AudioReader -> feed silero-vad -> when speech
starts, accumulate audio -> after >=1.5s silence, finalize the buffered
speech, run Whisper, and invoke on_transcript(text). No polling loops.
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np

from audio_capture import AudioReader, detect_monitor_source, capture_process
from logging_setup import get_logger

SAMPLE_RATE = 16000
VAD_THRESHOLD = 0.3
SILENCE_SECONDS = 1.5
MAX_BUFFER_SECONDS = 30.0  # safety cap per utterance
MIN_SPEECH_SECONDS = 0.3    # ignore tiny blips
MIN_UTTERANCE_SECONDS = 1.2  # debounce: skip utterances with < this much actual speech
LEVEL_LOG_SECONDS = 2.0     # how often to log audio level / vad for diagnostics


class Pipeline:
    def __init__(self, on_transcript, on_error=None, whisper_model="small.en"):
        self.on_transcript = on_transcript
        self.on_error = on_error or (lambda *a, **k: None)
        self.on_level = None  # optional: called with (peak, max_vad) periodically
        self.whisper_model = whisper_model
        self._log = get_logger("pipeline")
        self._stop = threading.Event()
        self._pause = threading.Event()
        self.thread: threading.Thread | None = None
        self._whisper = None
        self._vad = None

    def _load_models(self):
        from faster_whisper import WhisperModel
        import torch

        self._log.info("loading faster-whisper %s ...", self.whisper_model)
        self._whisper = WhisperModel(self.whisper_model, device="cpu", compute_type="int8")

        # Load silero-vad from a bundled TorchScript JIT (no torchaudio needed).
        self._log.info("loading silero-vad (local JIT) ...")
        jit_path = os.path.join(os.path.dirname(__file__), "models", "silero_vad.jit")
        if not os.path.exists(jit_path):
            self._log.error("missing %s — run the setup step that bundles it", jit_path)
            raise FileNotFoundError(jit_path)
        self._vad = torch.jit.load(jit_path).to("cpu").eval()
        self._log.info("models ready")

    @staticmethod
    def _vad_prob(vad, chunk: np.ndarray) -> float:
        import torch
        # Meeting/monitor audio is often quiet (peak ~0.05); silero-vad expects
        # roughly speech-level input, so normalize frames above the noise floor
        # to ~0.9 peak before scoring. Frames that are essentially silence stay
        # silent (no false gain-up of pure noise).
        c = chunk.astype(np.float32, copy=True)
        peak = float(np.abs(c).max())
        if peak > 0.005:
            c = c / (peak + 1e-9) * 0.9
        with torch.no_grad():
            # silero-vad expects a (1, N) float32 tensor at 16kHz.
            t = torch.from_numpy(c).unsqueeze(0)
            return float(vad(t, SAMPLE_RATE).item())

    def start(self):
        self._stop.clear()
        self._pause.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self._stop.set()

    def set_paused(self, paused: bool):
        if paused:
            self._pause.set()
        else:
            self._pause.clear()

    def _run(self):
        try:
            self._load_models()
        except Exception as exc:  # noqa: BLE001
            self._log.error("model load failed: %s", exc)
            self.on_error("model_load", exc)
            return

        source = detect_monitor_source()
        if not source:
            self._log.error("no monitor source")
            self.on_error("no_source", RuntimeError("no monitor source"))
            return

        proc = capture_process(source)
        reader = AudioReader(proc, chunk_seconds=0.1)
        self._log.info("capturing from %s", source)

        vad_window = 512  # 32ms @16k — silero-vad minimum frame
        speech_buf = []
        silence_samples = 0
        speech_samples = 0   # count of actual speech audio (for debounce)
        in_speech = False
        last_log = 0.0
        win_peak = 0.0
        win_max_vad = 0.0

        while not self._stop.is_set():
            if self._pause.is_set():
                time.sleep(0.1)
                continue
            chunk = reader.read_chunk()
            if chunk is None:
                break

            cpeak = float(np.abs(chunk).max())
            win_peak = max(win_peak, cpeak)

            # Run VAD on 30ms sub-frames for stability.
            speech_now = False
            for i in range(0, len(chunk), vad_window):
                sub = chunk[i:i + vad_window]
                if sub.shape[0] < vad_window:
                    continue
                vp = self._vad_prob(self._vad, sub)
                win_max_vad = max(win_max_vad, vp)
                if vp >= VAD_THRESHOLD:
                    speech_now = True
                    break

            if speech_now:
                in_speech = True
                silence_samples = 0
                speech_samples += len(chunk)
                speech_buf.append(chunk)
            elif in_speech:
                silence_samples += len(chunk)
                speech_buf.append(chunk)
                if silence_samples >= int(SILENCE_SECONDS * SAMPLE_RATE):
                    self._finalize(speech_buf, speech_samples)
                    speech_buf = []
                    in_speech = False
                    silence_samples = 0
                    speech_samples = 0

            # Safety: cap utterance length.
            if in_speech and sum(len(c) for c in speech_buf) > int(MAX_BUFFER_SECONDS * SAMPLE_RATE):
                self._finalize(speech_buf, speech_samples)
                speech_buf = []
                in_speech = False
                silence_samples = 0
                speech_samples = 0

            # Periodic diagnostics.
            now = time.time()
            if now - last_log >= LEVEL_LOG_SECONDS:
                last_log = now
                self._log.info(
                    "level peak=%.4f max_vad=%.3f in_speech=%s",
                    win_peak, win_max_vad, in_speech,
                )
                if self.on_level:
                    self.on_level(win_peak, win_max_vad)
                win_peak = 0.0
                win_max_vad = 0.0

        reader.close()
        self._log.info("pipeline stopped")

    def _finalize(self, buf, speech_samples=None):
        audio = np.concatenate(buf) if buf else np.array([], dtype=np.float32)
        if audio.shape[0] < int(MIN_SPEECH_SECONDS * SAMPLE_RATE):
            return
        # Debounce: skip utterances with too little actual speech (filler words,
        # short blips) so we don't spam Gemini with fragments like "So..." / "yeah".
        if speech_samples is not None and speech_samples < int(MIN_UTTERANCE_SECONDS * SAMPLE_RATE):
            self._log.info(
                "skipped short utterance (%.2fs speech < %.2fs)",
                speech_samples / SAMPLE_RATE, MIN_UTTERANCE_SECONDS,
            )
            return
        # Normalize quiet monitor audio up to a healthy level for Whisper.
        peak = np.max(np.abs(audio))
        if peak > 1e-4:
            audio = (audio / peak * 0.95).astype(np.float32)
        try:
            segs, _ = self._whisper.transcribe(
                audio, language="en", beam_size=5,
                vad_filter=False,
            )
            text = " ".join(s.text for s in segs).strip()
        except Exception as exc:  # noqa: BLE001
            self._log.error("whisper failed: %s", exc)
            self.on_error("whisper", exc)
            return
        # Ignore near-empty or single-token transcripts (Whisper hallucinations).
        if text and len(text.split()) >= 2:
            self._log.info("transcribed: %s", text[:120])
            self.on_transcript(text)
        elif text:
            self._log.info("skipped trivial transcript: %r", text)
