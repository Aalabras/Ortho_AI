
# --- audio_processing.py  ---
"""
Audio Processing Module for OrthoAI
Handles audio recording, processing, and file management.
"""
import wave, os, logging
from datetime import datetime
from pydub import AudioSegment
from pydub.effects import normalize as pydub_normalize
try:
    import pyaudio
    _HAVE_PYAUDIO = True
except Exception:
    pyaudio = None
    _HAVE_PYAUDIO = False
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AudioProcessor:
    def __init__(self, sample_rate=16000, channels=1, chunk_size=1024, enable_recording=False):
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.audio_format = None
        self.recording = False
        self.frames = []
        self.stream = None
        self.audio = None
        self.recordings_dir = "recordings"
        self.processed_dir = "processed_audio"
        os.makedirs(self.recordings_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        self.enable_recording = bool(enable_recording)
        if self.enable_recording:
            self._initialize_audio()

    def _initialize_audio(self):
        if not _HAVE_PYAUDIO:
            logger.warning("PyAudio not available; recording is disabled.")
            self.audio = None
            self.audio_format = None
            return
        try:
            self.audio = pyaudio.PyAudio()
            self.audio_format = pyaudio.paInt16
            logger.info("Audio processor initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize audio: {e}")
            self.audio = None
            self.audio_format = None
            raise

    def record_audio(self, duration=60):
        if not self.enable_recording or not self.audio or self.audio_format is None:
            raise RuntimeError("Recording is disabled or PyAudio is unavailable.")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"recording_{timestamp}.wav"
        output_path = os.path.join(self.recordings_dir, output_filename)
        try:
            self.frames = []
            self.recording = True
            self.stream = self.audio.open(format=self.audio_format, channels=self.channels, rate=self.sample_rate, input=True, frames_per_buffer=self.chunk_size)
            logger.info(f"Recording audio for {duration} seconds...")
            for _ in range(0, int(self.sample_rate / self.chunk_size * duration)):
                if self.recording:
                    data = self.stream.read(self.chunk_size, exception_on_overflow=False)
                    self.frames.append(data)
                else:
                    break
            if self.stream:
                try:
                    self.stream.stop_stream()
                finally:
                    self.stream.close()
                self.stream = None
            self._save_recording(output_path)
            logger.info(f"Audio recorded successfully: {output_path}")
            return output_path
        except Exception as e:
            logger.error(f"Recording failed: {e}")
            if self.stream:
                try:
                    self.stream.stop_stream()
                except Exception:
                    pass
                self.stream.close()
                self.stream = None
            raise

    def _save_recording(self, filepath):
        if not self.audio:
            raise RuntimeError("Cannot save recording; audio interface not initialized.")
        with wave.open(filepath, 'wb') as wf:
            wf.setnchannels(self.channels)
            sampwidth = 2
            if self.audio and self.audio_format is not None:
                try:
                    sampwidth = self.audio.get_sample_size(self.audio_format)
                except Exception:
                    pass
            wf.setsampwidth(sampwidth)
            wf.setframerate(self.sample_rate)
            wf.writeframes(b''.join(self.frames))

    def stop_recording(self):
        self.recording = False
        if self.stream:
            try:
                self.stream.stop_stream()
            except Exception:
                pass
            self.stream.close()
            self.stream = None
        logger.info("Recording stopped")

    def upload_audio(self, file_path):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        try:
            self._validate_audio_file(file_path)
            standardized_path = self.standardize_audio(file_path)
            logger.info(f"Audio uploaded and standardized: {standardized_path}")
            return standardized_path
        except Exception as e:
            logger.error(f"Audio upload failed: {e}")
            raise

    def _validate_audio_file(self, file_path):
        try:
            audio = AudioSegment.from_file(file_path)
            file_size = os.path.getsize(file_path) / (1024 * 1024)
            if file_size > 100:
                raise ValueError("Audio file too large. Maximum size is 100MB.")
            if len(audio) <= 0:
                raise ValueError("Audio appears to be empty.")
            logger.info(f"Audio file validated: {file_path}")
        except Exception as e:
            raise ValueError(f"Invalid audio file: {e}")

    def standardize_audio(self, file_path, target_sr=16000, mono=True):
        try:
            audio = AudioSegment.from_file(file_path)
            if mono:
                audio = audio.set_channels(1)
            audio = audio.set_frame_rate(target_sr).set_sample_width(2)
            audio = pydub_normalize(audio)
            base = os.path.splitext(os.path.basename(file_path))[0]
            out_path = os.path.join(self.processed_dir, f"{base}_std.wav")
            audio.export(out_path, format="wav")
            return out_path
        except Exception as e:
            raise RuntimeError(f"Failed to standardize audio: {e}")

    def list_processed_files(self):
        try:
            files = []
            for f in os.listdir(self.processed_dir):
                if f.lower().endswith(('.wav', '.mp3', '.m4a', '.flac', '.ogg', '.aac')):
                    files.append(f)
            return sorted(files)
        except Exception as e:
            logger.error(f"Error listing files: {e}")
            return []

    def __del__(self):
        try:
            if getattr(self, 'stream', None):
                try:
                    self.stream.stop_stream()
                except Exception:
                    pass
                self.stream.close()
                self.stream = None
            if getattr(self, 'audio', None):
                self.audio.terminate()
        except Exception:
            pass
