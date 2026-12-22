"""
OrthoAI GUI — Medical Speech-to-Report Assistant
(with audio recording, upload, progress bar, and LLM summarizer)
"""

import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox
import threading, os
from audio_processing import AudioProcessor
from transcription_script import ClinicalTranscriber
from summarizer import generate_medical_document


class OrthoAIApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🩺 OrthoAI — Clinical Assistant")
        self.root.geometry("900x700")
        self.root.configure(bg="#f7f9fb")

        # --- Initialize modules ---
        self.audio_processor = AudioProcessor(enable_recording=True)
        self.transcriber = ClinicalTranscriber(model_size="tiny", lazy_load=True)

        # --- GUI setup ---
        self._setup_styles()
        self._build_ui()

    # ----------------------------
    # GUI Layout
    # ----------------------------
    def _setup_styles(self):
        style = ttk.Style()
        style.configure("TButton", font=("Segoe UI", 11), padding=6)
        style.configure("TLabel", font=("Segoe UI", 11))
        style.configure("TProgressbar", thickness=18)

    def _build_ui(self):
        header = ttk.Label(self.root, text="OrthoAI — Medical Speech-to-Report",
                           font=("Segoe UI", 18, "bold"), background="#f7f9fb")
        header.pack(pady=15)

        btn_frame = ttk.Frame(self.root)
        btn_frame.pack(pady=10)

        self.record_btn = ttk.Button(btn_frame, text="🎙️ Record (60s)", command=self._start_recording_thread)
        self.record_btn.grid(row=0, column=0, padx=5)

        self.upload_btn = ttk.Button(btn_frame, text="📂 Upload Audio", command=self._upload_audio)
        self.upload_btn.grid(row=0, column=1, padx=5)

        self.transcribe_btn = ttk.Button(btn_frame, text="🧠 Transcribe", command=self._transcribe_audio_thread)
        self.transcribe_btn.grid(row=0, column=2, padx=5)

        self.report_btn = ttk.Button(btn_frame, text="📄 Generate Report", command=self._generate_report_thread)
        self.report_btn.grid(row=0, column=3, padx=5)

        # Progress bar
        self.progress = ttk.Progressbar(self.root, orient="horizontal", mode="determinate", length=400)
        self.progress.pack(pady=10)

        # Transcription area
        ttk.Label(self.root, text="📝 Transcription Output:", background="#f7f9fb",
                  font=("Segoe UI", 12, "bold")).pack(pady=5)
        self.transcription_box = scrolledtext.ScrolledText(self.root, wrap=tk.WORD, height=18,
                                                           font=("Consolas", 11))
        self.transcription_box.pack(padx=20, fill="both", expand=True)

        # Status label
        self.status_label = ttk.Label(self.root, text="Ready", background="#f7f9fb", font=("Segoe UI", 11))
        self.status_label.pack(pady=10)

        self.audio_path = None

    # ----------------------------
    # Recording & Upload
    # ----------------------------
    def _start_recording_thread(self):
        threading.Thread(target=self._record_audio, daemon=True).start()

    def _record_audio(self):
        try:
            self._set_status("🎙️ Recording for 60 seconds...")
            self.progress.start(10)
            self.audio_path = self.audio_processor.record_audio(duration=60)
            self.progress.stop()
            self._set_status(f"✅ Recording saved: {self.audio_path}")
        except Exception as e:
            self._set_status(f"❌ Recording error: {e}")

    def _upload_audio(self):
        path = filedialog.askopenfilename(filetypes=[("Audio Files", "*.wav *.mp3 *.m4a *.flac *.ogg")])
        if path:
            try:
                self._set_status("📤 Uploading and standardizing audio...")
                self.audio_path = self.audio_processor.upload_audio(path)
                self._set_status(f"✅ Audio loaded: {self.audio_path}")
            except Exception as e:
                self._set_status(f"❌ Upload failed: {e}")

    # ----------------------------
    # Transcription
    # ----------------------------
    def _transcribe_audio_thread(self):
        threading.Thread(target=self._transcribe_audio, daemon=True).start()

    def _transcribe_audio(self):
        if not self.audio_path:
            self._set_status("⚠️ Please record or upload an audio file first.")
            return
        try:
            self.progress.start(8)
            self._set_status("🧠 Transcribing audio...")
            data = self.transcriber.transcribe_audio(self.audio_path)
            text = data.get("text", "")
            self.transcription_box.delete("1.0", tk.END)
            self.transcription_box.insert(tk.END, text)
            self.progress.stop()
            self._set_status("✅ Transcription complete.")
        except Exception as e:
            self.progress.stop()
            self._set_status(f"❌ Transcription error: {e}")

    # ----------------------------
    # Report Generation
    # ----------------------------
    def _generate_report_thread(self):
        threading.Thread(target=self._generate_report, daemon=True).start()

    def _generate_report(self):
        text = self.transcription_box.get("1.0", "end").strip()
        if not text:
            self._set_status("⚠️ Please transcribe or paste text first.")
            return
        try:
            self._set_status("📄 Generating medical report...")
            self.progress.start(12)
            result = generate_medical_document(text)
            self.progress.stop()
            if result.get("success"):
                path = result["filepath"]
                self._set_status(f"✅ Report generated successfully: {path}")
                messagebox.showinfo("Success", f"Report saved at:\n{path}")
            else:
                self._set_status(f"❌ Report failed: {result.get('error')}")
        except Exception as e:
            self.progress.stop()
            self._set_status(f"❌ Error: {e}")

    # ----------------------------
    # UI Helpers
    # ----------------------------
    def _set_status(self, msg):
        # Safe UI update from any thread
        self.root.after(0, lambda: self.status_label.config(text=msg))


if __name__ == "__main__":
    root = tk.Tk()
    app = OrthoAIApp(root)
    root.mainloop()
