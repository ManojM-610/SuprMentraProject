"""
voice.py — Text-to-speech for the Patient Intent Engine.

ROOT CAUSE OF SILENCE ON WINDOWS:
    pyttsx3 on Windows uses SAPI5 via COM.  COM objects are apartment-threaded
    — they MUST be used on the thread that created them.  Sharing one engine
    across threads causes SILENT failures (no exception, no sound).

FIX:
    Each speak() spawns a daemon thread that creates its OWN pyttsx3 engine,
    speaks the text, then destroys the engine.  A threading.Lock prevents
    overlapping utterances.  The lock is acquired before the thread starts
    and released by the thread when it finishes.
"""

from __future__ import annotations
import threading
import config


class VoiceOutput:
    """
    Reliable, non-blocking TTS for Windows.
    Each utterance runs in its own thread with its own pyttsx3 engine.
    """

    def __init__(self) -> None:
        self.enabled   = False
        self._voice_id = None
        self._lock     = threading.Lock()

        if not config.SPEECH_ENABLED:
            print("[TTS] Disabled via config.")
            return

        try:
            import pyttsx3
            eng    = pyttsx3.init()
            voices = eng.getProperty("voices") or []
            # Pick index 1 (often female / clearer) if available.
            idx    = 1 if len(voices) > 1 else 0
            self._voice_id = voices[idx].id if voices else None
            eng.stop()
            self.enabled = True
            print(f"[TTS] Ready — {len(voices)} voice(s). Per-thread engine mode.")
        except Exception as e:
            print(f"[TTS] Init check failed ({e}). Running silent.")

    # ─────────────────────────────────────────────────────────────────
    def speak(self, text: str) -> None:
        """
        Fire-and-forget: speaks *text* in a background thread.
        Drops the call if TTS is already speaking (no queue build-up).
        """
        if not self.enabled or not config.SPEECH_ENABLED:
            return

        # Non-blocking acquire: if lock is taken, previous speech is running.
        if not self._lock.acquire(blocking=False):
            return                                  # drop — avoid audio pile-up

        # Lock is now held by THIS call; the worker thread will release it.
        t = threading.Thread(
            target=self._worker,
            args=(text, self._voice_id, self._lock),
            daemon=True,
            name="tts",
        )
        t.start()

    # ─────────────────────────────────────────────────────────────────
    @staticmethod
    def _worker(text: str, voice_id, lock: threading.Lock) -> None:
        """
        Runs in a daemon thread.
        Creates a FRESH pyttsx3 engine on THIS thread (COM thread-safety).
        Releases the lock when done so the next speak() can proceed.
        """
        try:
            import pyttsx3
            eng = pyttsx3.init()
            eng.setProperty("rate",   145)
            eng.setProperty("volume", 1.0)
            if voice_id:
                eng.setProperty("voice", voice_id)
            eng.say(text)
            eng.runAndWait()
            eng.stop()
        except Exception as e:
            print(f"[TTS] Speech error: {e}")
        finally:
            try:
                lock.release()
            except RuntimeError:
                pass

    def shutdown(self) -> None:
        """No persistent resources — each thread is self-contained."""
        pass
