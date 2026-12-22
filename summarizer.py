# --- summarizer.py ---
"""
OrthoAI – Professional Medical Summarizer 
For Flan-T5-Large | Forces structured, clinical summaries
"""

import os
from datetime import datetime
from transformers import pipeline
from docx import Document
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT

print("🧠 Loading Flan-T5-Large for structured medical summarization...")
generator = pipeline("text2text-generation", model="google/flan-t5-large", truncation=True)

# -------------------------------------------------------------
# Ask helper
# -------------------------------------------------------------
def ask(question: str, transcript: str) -> str:
    """
    Ask Flan-T5 a clinically-specific question with strict instruction
    to summarize and NOT repeat full transcript text.
    """
    prompt = f"""
You are a clinical documentation assistant specialized in orthopedic and sports injuries.
Analyze the transcript below and answer ONLY the question.
Do NOT copy or repeat full sentences.
Respond concisely in clinical, bullet-style English.
If information is missing, infer what is typical for this presentation (e.g., twisted knee → ligament sprain).
If truly unknown, write "Not specified".

Transcript:
\"\"\"{transcript.strip()}\"\"\"

Question:
{question}

Answer clearly, using bullet points (•) when listing multiple items.
Avoid repeating patient narratives or filler text.
"""
    try:
        output = generator(
            prompt,
            max_new_tokens=250,
            temperature=0.35,
            top_p=0.9,
            do_sample=False
        )[0]["generated_text"].strip()
        if output.lower().startswith("answer"):
            output = output.split(":", 1)[-1].strip()
        return output or "Not specified"
    except Exception as e:
        return f"Error: {e}"

# -------------------------------------------------------------
# Main summarizer
# -------------------------------------------------------------
def generate_medical_document(audio_text: str) -> dict:
    """Main OrthoAI summarizer entry point"""
    text = audio_text.strip()
    print("🩺 Running structured medical summarization...")

    # Base demographic extraction
    name = ask("What is the patient's name? (e.g., 'Alex Choms')", text)
    age = ask("What is the patient's age (just number)?", text)
    if any(c.isdigit() for c in age):
        age = ''.join(c for c in age if c.isdigit())
    elif "unknown" in age.lower():
        age = "Unknown"

    # Section questions
    queries = {
        "Chief Complaint": "Summarize the main orthopedic issue in 5-8 words (e.g., 'Right knee pain after twisting').",
        "Symptoms": "List 2-5 key symptoms as bullet points (•), such as pain, swelling, limited motion.",
        "Medications": "List any medications taken with context (e.g., • Ibuprofen – self-administered). If none, say 'No current medications'.",
        "Chronic Diseases": "List chronic diseases (•) or say 'No chronic diseases'.",
        "Surgeries": "List past surgeries (•) or say 'No previous surgeries'.",
        "Clinical Findings": "Summarize objective findings (•) such as swelling, tenderness, ROM limitation.",
        "Assessment": "Provide short diagnostic impression (e.g., 'Suspected ligament sprain or meniscus tear').",
        "Treatment Recommendations": "List 3-5 orthopedic management steps (•) such as RICE, NSAIDs, imaging, rehab, follow-up.",
        "Follow-up": "State follow-up plan and timeframe in 1-2 lines.",
        "SOAP Summary": "Write a brief 4-line SOAP (S, O, A, P) summary in professional medical tone."
    }

    results = {}
    for key, question in queries.items():
        print(f"🧩 Extracting {key}...")
        results[key] = ask(question, text)

    # ---------------------------------------------------------
    # Build Word report
    # ---------------------------------------------------------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(os.getcwd(), "medical_reports")
    os.makedirs(out_dir, exist_ok=True)
    filepath = os.path.join(out_dir, f"Medical_Report_{timestamp}.docx")

    doc = Document()
    title = doc.add_heading("Orthopedic Sports Medicine Consultation", 0)
    title.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER

    def add_section(title_text, content):
        doc.add_heading(title_text, level=1)
        if "•" in content:
            for line in content.splitlines():
                if line.strip().startswith("•"):
                    doc.add_paragraph(line.strip()[1:].strip(), style="List Bullet")
                elif line.strip():
                    doc.add_paragraph(line.strip())
        else:
            doc.add_paragraph(content or "Not specified")

    # Patient Info
    doc.add_heading("Patient Information", level=1)
    doc.add_paragraph(f"Name: {name}")
    doc.add_paragraph(f"Age: {age if age else 'Unknown'}")

    for section in [
        "Chief Complaint", "Symptoms", "Medications", "Chronic Diseases",
        "Surgeries", "Clinical Findings", "Assessment",
        "Treatment Recommendations", "Follow-up", "SOAP Summary"
    ]:
        add_section(section, results[section])

    footer = doc.add_paragraph("Generated by OrthoAI • " + datetime.now().strftime("%Y-%m-%d %H:%M"))
    footer.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    doc.save(filepath)

    print(f"✅ Structured report generated: {filepath}")
    return {
        "success": True,
        "filepath": filepath,
        "answers": {"Name": name, "Age": age, **results}
    }
