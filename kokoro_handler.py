# kokoro_handler.py

import logging
from PyQt5.QtCore import QObject, QThread, pyqtSignal
import sounddevice as sd
import numpy as np # <-- 1. Import numpy

# --- Voice Definitions ---
# This list is correct from the last fix.
AVAILABLE_VOICES = {
    # American English - Female
    "US Female: Bella": "af_bella",
    "US Female: Sarah": "af_sarah",
    "US Female: Nicole": "af_nicole",
    "US Female: Sky": "af_sky",
    "US Female: Heart": "af_heart",
    
    # American English - Male
    "US Male: Adam": "am_adam",
    "US Male: Michael": "am_michael",

    # British English - Female
    "UK Female: Emma": "bf_emma",
    "UK Female: Isabella": "bf_isabella",

    # British English - Male
    "UK Male: George": "bm_george",
    "UK Male: Lewis": "bm_lewis",
}

class TTSWorker(QThread):
    """
    A dedicated worker thread to handle TTS generation and playback,
    ensuring the main UI never freezes.
    """
    status_update = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, pipeline, text, voice_code):
        super().__init__()
        self.pipeline = pipeline
        self.text = text
        self.voice_code = voice_code

    def run(self):
        try:
            self.status_update.emit("Generating speech...")
            
            generator = self.pipeline(self.text, voice=self.voice_code)
            
            # --- START OF THE FIX ---
            
            # 2. Create an empty list to hold all audio chunks.
            audio_chunks = []
            
            # 3. Loop through the entire generator, collecting every chunk.
            for i, (gs, ps, audio) in enumerate(generator):
                audio_chunks.append(audio)
            
            # 4. Check if any audio was produced.
            if not audio_chunks:
                raise ValueError("Kokoro TTS did not produce any audio output.")

            # 5. Concatenate all the chunks into a single audio array.
            full_audio = np.concatenate(audio_chunks)

            # --- END OF THE FIX ---

            self.status_update.emit("Playing audio...")
            
            # 6. Play the complete, concatenated audio.
            sd.play(full_audio, samplerate=24000)
            sd.wait() # This blocks its own thread, but not the main UI.

            self.status_update.emit("Finished playing audio.")

        except Exception as e:
            logging.error(f"Error in TTSWorker: {e}")
            self.error.emit(str(e))


class KokoroManager(QObject):
    """
    Manages Kokoro TTS functionality, including pipeline initialization
    and triggering non-blocking speech generation.
    """
    status_update = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.pipeline = None
        self.tts_worker = None
        self._initialize_pipeline()

    def _initialize_pipeline(self):
        try:
            from kokoro import KPipeline
            self.pipeline = KPipeline(lang_code='a') 
            logging.info("Kokoro TTS Pipeline initialized successfully.")
        except ImportError:
            logging.error("Kokoro library not found. TTS will be disabled.")
            self.pipeline = None
        except Exception as e:
            logging.error(f"Failed to initialize Kokoro TTS pipeline: {e}")
            self.pipeline = None

    def is_available(self):
        return self.pipeline is not None

    def get_available_voices(self):
        return list(AVAILABLE_VOICES.keys())

    def speak(self, text: str, voice_name: str):
        if not self.is_available() or (self.tts_worker and self.tts_worker.isRunning()):
            return

        voice_code = AVAILABLE_VOICES.get(voice_name)
        if not voice_code:
            self.error.emit(f"Unknown voice name: {voice_name}")
            return

        self.tts_worker = TTSWorker(self.pipeline, text, voice_code)
        self.tts_worker.status_update.connect(self.status_update)
        self.tts_worker.error.connect(self.error)
        self.tts_worker.start()