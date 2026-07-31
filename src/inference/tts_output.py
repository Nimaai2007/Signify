"""
Text-to-speech output for the translated English sentence, using pyttsx3
(fully offline, no API key needed — a reasonable default for a live demo
where you don't want a network dependency).
"""

import pyttsx3

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class TTSEngine:
    def __init__(self, rate: int = 160, volume: float = 1.0):
        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", rate)
        self.engine.setProperty("volume", volume)

    def speak(self, text: str):
        if not text.strip():
            return
        logger.info(f"TTS speaking: '{text}'")
        self.engine.say(text)
        self.engine.runAndWait()
