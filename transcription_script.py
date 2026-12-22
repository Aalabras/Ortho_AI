
# --- transcription_script.py  ---
"""
Transcription Module for Clinical Orthopedic Assistant
Uses OpenAI Whisper for accurate medical speech-to-text conversion.
"""
import os, logging, json
from datetime import datetime
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ClinicalTranscriber:
    def __init__(self, model_size="base", device=None, save_outputs=True, lazy_load=True):
        self.model_size = model_size
        self.device = device
        self.save_outputs = save_outputs
        self.lazy_load = lazy_load
        self.transcripts_dir = "transcripts"
        self.model = None
        os.makedirs(self.transcripts_dir, exist_ok=True)
        if not lazy_load:
            self._load_model()

    def _load_model(self):
        try:
            import whisper, torch
            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Loading Whisper model '{self.model_size}' on {self.device}")
            self.model = whisper.load_model(self.model_size, device=self.device)
            logger.info("Whisper model loaded successfully")
        except Exception as e:
            logger.warning(f"Falling back to dummy transcriber: {e}")
            self.model = None

    def transcribe_audio(self, audio_path, include_timestamps=True):
        try:
            if not os.path.exists(audio_path):
                raise FileNotFoundError(f"Audio file not found: {audio_path}")
            if self.model is None:
                try:
                    self._load_model()
                except Exception:
                    pass
            logger.info(f"Transcribing audio: {audio_path}")
            if self.model is not None:
                result = self.model.transcribe(audio_path)
                duration = 0
                if "segments" in result and result["segments"]:
                    duration = result["segments"][-1].get("end", 0)
                text = result.get("text", "").strip()
                language = result.get("language", "unknown")
            else:
                text = "[Dummy transcription: model unavailable]"
                language = "en"
                duration = 0
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            original_name = os.path.splitext(os.path.basename(audio_path))[0]
            output_filename = f"transcript_{original_name}_{timestamp}"
            transcription_data = {
                "audio_file": audio_path,
                "transcription_timestamp": timestamp,
                "text": text,
                "language": language,
                "duration": duration
            }
            if self.save_outputs:
                json_path = os.path.join(self.transcripts_dir, f"{output_filename}.json")
                txt_path = os.path.join(self.transcripts_dir, f"{output_filename}.txt")
                try:
                    with open(json_path, "w", encoding="utf-8") as f:
                        json.dump(transcription_data, f, indent=2, ensure_ascii=False)
                    with open(txt_path, "w", encoding="utf-8") as f:
                        f.write(text)
                    logger.info(f"Transcription saved to: {json_path} and {txt_path}")
                except Exception as save_err:
                    logger.warning(f"Could not save transcription: {save_err}")
            return transcription_data
        except Exception as e:
            logger.error(f"Error transcribing audio: {str(e)}")
            raise RuntimeError(str(e))

    def get_transcription_text(self, transcription_data):
        return transcription_data.get("text", "")

    def list_transcriptions(self):
        try:
            files = []
            for f in os.listdir(self.transcripts_dir):
                if f.endswith('.json'):
                    files.append(f)
            return sorted(files)
        except Exception as e:
            logger.error(f"Error listing transcriptions: {str(e)}")
            return []

    def clear_transcriptions(self):
        removed = 0
        try:
            for f in os.listdir(self.transcripts_dir):
                if f.endswith(".json") or f.endswith(".txt"):
                    os.remove(os.path.join(self.transcripts_dir, f))
                    removed += 1
            logger.info(f"Cleared {removed} transcription files.")
        except Exception as e:
            logger.warning(f"Could not clear some files: {e}")

    def __del__(self):
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
