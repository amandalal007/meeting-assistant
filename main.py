#!/usr/bin/env python3
"""
main.py — entry point launched by start.sh.

Wires together: config -> Gemini client -> Whisper/VAD pipeline -> PyQt6
overlay -> system tray. Starts only on manual launch; all clean teardown on Quit.
"""

from __future__ import annotations

import sys
import threading

from PyQt6.QtWidgets import QApplication

from config import load_api_key, setup_logging
from logging_setup import get_logger
from gemini_client import GeminiClient
from pipeline import Pipeline
from overlay_qt import Overlay
from tray_icon import TrayIcon

LOG = get_logger("main")


def main():
    setup_logging()
    api_key = load_api_key()
    LOG.info("starting AI meeting assistant")

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    gemini = GeminiClient(api_key)

    overlay = Overlay(on_context_change=gemini.set_context)
    overlay.set_status("Loading models…")
    overlay.resize(440, 360)  # taller so several Q&A entries are visible; scrolls for more
    overlay.show()

    def on_transcript(text: str):
        try:
            overlay.set_status("Thinking…")
            answer = gemini.generate(text)
            overlay.add_qa(text, answer)
            overlay.set_status("Listening…")
            LOG.info("answer rendered (%d chars)", len(answer))
        except Exception as exc:  # noqa: BLE001
            LOG.error("gemini error: %s", exc)
            overlay.set_status("Gemini error — see log")
            overlay.show_error()

    def on_error(kind: str, exc: Exception):
        LOG.error("pipeline error [%s]: %s", kind, exc)
        overlay.set_status(f"Error: {kind}")
        overlay.show_error()

    pipeline = Pipeline(on_transcript=on_transcript, on_error=on_error)
    pipeline.on_level = lambda peak, max_vad: (
        overlay.set_status("Listening…" if peak > 0.002 else "⚠ No audio on monitor")
    )
    pipeline.start()  # models load + capture begins immediately (listening)
    overlay.set_status("Listening…")

    state = {"paused": False, "overlay_visible": True}

    def toggle_overlay():
        state["overlay_visible"] = not state["overlay_visible"]
        overlay.setVisible(state["overlay_visible"])

    def quit_all():
        LOG.info("quit requested")
        pipeline.stop()
        overlay.hide()
        app.quit()

    tray = TrayIcon(
        app,
        overlay,
        callbacks={
            "start": lambda: (pipeline.set_paused(False), overlay.set_status("Listening…")),
            "pause": lambda paused: (
                pipeline.set_paused(paused),
                overlay.set_status("Paused" if paused else "Listening…"),
            ),
            "toggle_overlay": toggle_overlay,
            "toggle_ctx": overlay.toggle_context,
            "quit": quit_all,
        },
    )

    # Auto-clean on app exit.
    app.aboutToQuit.connect(lambda: pipeline.stop())
    sys.exit(app.exec())


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        LOG.exception("fatal: %s", exc)
        sys.exit(1)
