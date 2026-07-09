# Meeting Assistant — Live AI Notes Overlay

A privacy-first desktop companion for interviews and meetings. It listens to the
system audio (the *other* person's voice through your speakers/headphones),
transcribes it locally with Whisper, and streams concise AI answers into a
translucent always-on-top overlay — without ever recording audio to disk.

Built for the candidate who wants live, on-screen hints during a technical
interview without touching the mic or the shared screen.

## Features

- **Privacy by design** — captures the **monitor** of your default audio output
  (what's coming *out* of your speakers), never the microphone, and writes
  **nothing** to disk. The audio never leaves the process except as a text
  transcript sent to Gemini.
- **Local VAD** — `silero-vad` runs as a bundled TorchScript JIT model
  (`models/silero_vad.jit`); no network, no `torchaudio` dependency.
- **Live transcription** — `faster-whisper` (`small.en`, int8 CPU) turns speech
  into text.
- **Smart answers** — a system instruction turns each question into tight
  Markdown notes / code suggestions via Gemini 2.5 Flash.
- **Scrollback overlay** — PyQt6 borderless, draggable, always-on-top window
  that keeps the full Q&A history for the session (newest on top).
- **One-command launcher** — `aiassist` toggles start/stop; also a desktop menu
  entry.

## Architecture

```
                 monitor of default sink (speakers/headphones)
                              │  parec (raw f32 @16k, no disk)
                              ▼
   audio_capture.py ──► pipeline.py (background thread)
                              │  • silero-vad JIT  → speech segments
                              │  • faster-whisper → transcript
                              ▼
                       gemini_client.py → Gemini 2.5 Flash (Markdown)
                              │
                              ▼
                   overlay_qt.py (PyQt6, thread-safe signals)
                   tray_icon.py  (start/pause, show/hide, quit)
```

Main loop (`main.py`): loads config → builds overlay + tray → starts the
pipeline. The pipeline runs off the GUI thread; all overlay updates are routed
through Qt signals so the UI never blocks or crashes on a background callback.

## Requirements

- Linux with PipeWire (or PulseAudio). Tested on Arch Linux / Wayland.
- Python 3.10+.
- A Gemini API key (free) from https://aistudio.google.com/app/apikey

## Setup

```bash
# 1. Clone & enter
cd ai_assistant_github
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Add your key (writes ~/.config/ai_assistant/config.ini)
cp config.ini.template ~/.config/ai_assistant/config.ini
#   then edit it and set gemini_api_key = YOUR_KEY

# 3. Run
./start.sh          # detached; tray icon appears
# or, foreground for debugging:
python3 main.py
```

### Launcher (optional)

Symlink `start.sh`/a small `aiassist` wrapper into `~/.local/bin` so you can run
`aiassist` (toggle) / `aiassist start` / `aiassist stop` / `aiassist status`.
A `.desktop` file can register it in your application menu.

## Usage

1. Join the call (only your screen is shared — the overlay stays private).
2. Click the tray icon → **Start Listening** (or it starts automatically).
3. When the other person speaks, answers appear in the overlay and accumulate
   as scrollback.
4. Quit from the tray or `aiassist stop`.

If the overlay shows **"⚠ No audio on monitor"**, your meeting audio isn't
reaching the captured sink — switch the default output or pick the right
monitor in `audio_capture.py`.

## Notes & lessons learned

- **`parec` over `pw-cat`** for monitor capture on this PipeWire setup: `pw-cat
  --format=f32` delivered near-silent, mis-scaled data, while `parec
  --format=float32le` gave correctly-scaled audio. Always trust the level meter.
- **Normalize before VAD** — meeting audio through a monitor is quiet (peak
  ~0.05). silero-vad expects roughly speech-level input, so each frame is
  normalized above a noise floor before scoring; otherwise speech is invisible.
- **Never touch Qt from a worker thread** — the original pipeline called
  overlay methods directly and crashed on the first transcript. Route updates
  through `pyqtSignal` to marshal onto the GUI thread.
- **Debounce** — utterances with < ~1.2s of actual speech (filler like "yeah",
  "so…") are dropped so Gemini isn't spammed.

## Files

| File | Responsibility |
|------|----------------|
| `config.py` | API key + cache/log paths |
| `audio_capture.py` | monitor capture (parec) → raw float32 |
| `pipeline.py` | VAD → Whisper → callback (off GUI thread) |
| `gemini_client.py` | Gemini 2.5 Flash, system instruction + context |
| `overlay_qt.py` | PyQt6 overlay + scrollback (thread-safe) |
| `tray_icon.py` | system tray controls |
| `main.py` | wiring / entry point |
| `models/silero_vad.jit` | bundled silero-vad TorchScript model |

## License

MIT — see [LICENSE](LICENSE).
