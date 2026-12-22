# Ortho_AI — Clinical Speech-to-Report Assistant

Research prototype that converts orthopedic consultations (60s recording or uploaded audio) into structured `.docx` clinical reports using **OpenAI Whisper** (`tiny`) and **google/flan-t5-large**.

## Modules
- `audio_processing.py`: Audio validation, optional PyAudio recording, and normalization (16 kHz mono WAV).
- `transcription_script.py`: Speech-to-text via Whisper with JSON/TXT export under `transcripts/`.
- `summarizer.py`: Clinical field extraction and Word export under `medical_reports/`.
- `Main.py`: CLI workflow.
- `ortho_ai_gui.py`: Tkinter desktop GUI.

## Setup & Run
1. Install **FFmpeg** and add it to `PATH`.
2. `pip install -r requirements.txt`
3. Run `python Main.py` or `python ortho_ai_gui.py`.

## Disclaimer & Caveats
- Research/educational prototype only; not a validated diagnostic device. Outputs require clinician review.
- `summarizer.py` loads `google/flan-t5-large` at import time; first run downloads model weights.
- `ortho_ai_gui.py` currently calls some Tkinter updates from background threads; moving them to `root.after(...)` is recommended.
