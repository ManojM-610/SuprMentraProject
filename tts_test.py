"""
Quick TTS smoke test — run with: python tts_test.py
You should hear three phrases spoken through your speakers.
"""
import time
from voice import VoiceOutput

v = VoiceOutput()
print("TTS enabled:", v.enabled)

if not v.enabled:
    print("TTS is disabled. Check that SPEECH_ENABLED=True in config.py")
else:
    phrases = [
        "Patient said YES",
        "Patient said NO",
        "Need Food",
        "Need Water",
        "Emergency",
    ]
    for phrase in phrases:
        print(f"Speaking: {phrase}")
        v.speak(phrase)
        time.sleep(3.5)   # wait for each utterance to finish before the next

    print("All phrases spoken. TTS is working!")
