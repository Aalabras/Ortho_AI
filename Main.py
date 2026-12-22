# --- Main.py (console version,60s recording, Whisper tiny) ---
"""
OrthoAI - Clinical Speech-to-Report
Steps:
1. Record or upload an audio file
2. Transcribe it to text using Whisper
3. Generate a medical report (Word)
"""

import os
import time
import torch
from audio_processing import AudioProcessor
from transcription_script import ClinicalTranscriber
from summarizer import generate_medical_document

def main():
    print("\n=== 🩺 OrthoAI: Clinical Speech-to-Report ===")
    print("1️⃣  Record new audio (1 minute)")
    print("2️⃣  Upload existing audio file")
    print("--------------------------------------------")

    choice = input("Select an option (1 or 2): ").strip()

    # Initialize core modules
    audio_proc = AudioProcessor(enable_recording=(choice == "1"))
    # Use tiny model for faster and safer load
    transcriber = ClinicalTranscriber(model_size="tiny", lazy_load=True)

    # Print device info
    print("\n⚙️  Environment Info:")
    print("   CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("   GPU device:", torch.cuda.get_device_name(0))
    else:
        print("   Running on CPU (slower, but works fine).")

    # Step 1: Get audio path
    if choice == "1":
        duration = 60  # fixed to 60 seconds
        print(f"🎙️ Recording for {duration} seconds ... please speak clearly.")
        audio_path = audio_proc.record_audio(duration)
    elif choice == "2":
        audio_path = input("Enter full path of audio file: ").strip()
        if not os.path.exists(audio_path):
            print("❌ File not found. Exiting.")
            return
        print("📤 Uploading and standardizing audio ...")
        audio_path = audio_proc.upload_audio(audio_path)
    else:
        print("❌ Invalid option.")
        return

    # Step 2: Transcribe
    print("\n🧠 Transcribing audio, please wait ...")
    t0 = time.time()
    try:
        transcription_data = transcriber.transcribe_audio(audio_path)
        transcript_text = transcriber.get_transcription_text(transcription_data)
    except Exception as e:
        print("❌ Transcription failed:", e)
        return
    t1 = time.time()
    print(f"✅ Transcription complete in {t1 - t0:.2f} sec")

    if transcript_text.strip().startswith("[Dummy"):
        print("⚠️ Whisper model not loaded correctly. Try re-running after installing 'openai-whisper'.")
        return

    print("\n--- Transcript---")
    print(transcript_text or "[No transcription text found]")
    print("------------------------------------")

    # Step 3: Generate medical report
    print("\n📄 Generating medical report ...")
    report_result = generate_medical_document(transcript_text)

    if report_result.get("success"):
        print("✅ Report generated successfully!")
        print("📁 File saved at:", report_result['filepath'])
    else:
        print("❌ Failed to generate report:", report_result.get("error"))

    print("\n--- End of Process ---")

if __name__ == "__main__":
    main()
