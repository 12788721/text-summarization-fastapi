from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from pypdf import PdfReader
from docx import Document
from pathlib import Path
import torch
import os
import tempfile


# -------------------------------------------------
# FastAPI app
# -------------------------------------------------
app = FastAPI(
    title="AI Text Summarization API",
    description="FastAPI app for summarizing text, PDF, DOCX, and TXT files using a fine-tuned T5 model.",
    version="1.0.0"
)


# -------------------------------------------------
# Model loading
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

# Your current model files are directly inside the models folder
MODEL_PATH = BASE_DIR / "models"

if not MODEL_PATH.exists():
    raise RuntimeError(f"Model folder not found: {MODEL_PATH}")

if not (MODEL_PATH / "config.json").exists():
    raise RuntimeError(f"config.json not found inside model folder: {MODEL_PATH}")

if not (MODEL_PATH / "model.safetensors").exists():
    raise RuntimeError(f"model.safetensors not found inside model folder: {MODEL_PATH}")

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading model from:", MODEL_PATH)
print("Using device:", device)

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

model = AutoModelForSeq2SeqLM.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
).to(device)

model.eval()

print("Model loaded successfully.")


# -------------------------------------------------
# Request schema for text summarization
# -------------------------------------------------
class TextRequest(BaseModel):
    text: str
    max_summary_length: int = 150
    min_summary_length: int = 40


# -------------------------------------------------
# Text chunking
# -------------------------------------------------
def split_text_into_chunks(text: str, max_words: int = 350):
    """
    T5 has an input token limit.
    This function splits long text into smaller word-based chunks.
    """
    words = text.split()
    chunks = []

    for i in range(0, len(words), max_words):
        chunk = " ".join(words[i:i + max_words])
        if chunk.strip():
            chunks.append(chunk)

    return chunks


# -------------------------------------------------
# Summarization function
# -------------------------------------------------
def summarize_text(
    text: str,
    max_summary_length: int = 150,
    min_summary_length: int = 40
):
    if not text or not text.strip():
        raise ValueError("Text is empty. Please provide valid text.")

    chunks = split_text_into_chunks(text)
    summaries = []

    for chunk in chunks:
        input_text = "summarize: " + chunk

        inputs = tokenizer(
            input_text,
            return_tensors="pt",
            max_length=512,
            truncation=True
        ).to(device)

        with torch.no_grad():
            summary_ids = model.generate(
                inputs["input_ids"],
                max_length=max_summary_length,
                min_length=min_summary_length,
                num_beams=4,
                length_penalty=2.0,
                early_stopping=True
            )

        summary = tokenizer.decode(
            summary_ids[0],
            skip_special_tokens=True
        )

        summaries.append(summary)

    final_summary = " ".join(summaries)

    return final_summary


# -------------------------------------------------
# PDF text extraction
# -------------------------------------------------
def extract_text_from_pdf(file_path: str):
    text = ""

    reader = PdfReader(file_path)

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


# -------------------------------------------------
# DOCX text extraction
# -------------------------------------------------
def extract_text_from_docx(file_path: str):
    document = Document(file_path)
    text = ""

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            text += paragraph.text + "\n"

    return text


# -------------------------------------------------
# TXT text extraction
# -------------------------------------------------
def extract_text_from_txt(file_path: str):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
        return file.read()


# -------------------------------------------------
# File extraction handler
# -------------------------------------------------
def extract_text_from_file(file_path: str, filename: str):
    filename = filename.lower()

    if filename.endswith(".pdf"):
        return extract_text_from_pdf(file_path)

    elif filename.endswith(".docx"):
        return extract_text_from_docx(file_path)

    elif filename.endswith(".txt"):
        return extract_text_from_txt(file_path)

    else:
        raise ValueError("Unsupported file type. Please upload PDF, DOCX, or TXT only.")


# -------------------------------------------------
# Home route
# -------------------------------------------------
@app.get("/")
def home():
    return {
        "message": "AI Text Summarization API is running successfully.",
        "model": "Fine-tuned T5 summarization model",
        "model_path": str(MODEL_PATH),
        "device": device,
        "routes": {
            "swagger_docs": "http://127.0.0.1:8000/docs",
            "summarize_text": "/summarize-text",
            "summarize_file": "/summarize-file"
        },
        "supported_file_types": ["pdf", "docx", "txt"]
    }


# -------------------------------------------------
# Text summarization API
# -------------------------------------------------
@app.post("/summarize-text")
def summarize_text_api(request: TextRequest):
    try:
        summary = summarize_text(
            text=request.text,
            max_summary_length=request.max_summary_length,
            min_summary_length=request.min_summary_length
        )

        return {
            "input_type": "text",
            "original_word_count": len(request.text.split()),
            "summary_word_count": len(summary.split()),
            "summary": summary
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# -------------------------------------------------
# File summarization API
# -------------------------------------------------
@app.post("/summarize-file")
async def summarize_file_api(file: UploadFile = File(...)):
    allowed_extensions = [".pdf", ".docx", ".txt"]

    filename = file.filename.lower()

    if not any(filename.endswith(ext) for ext in allowed_extensions):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload PDF, DOCX, or TXT file."
        )

    temp_file_path = None

    try:
        suffix = os.path.splitext(filename)[1]

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            file_content = await file.read()
            temp_file.write(file_content)
            temp_file_path = temp_file.name

        extracted_text = extract_text_from_file(temp_file_path, filename)

        if not extracted_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text found in the uploaded file. If it is a scanned PDF, OCR is required."
            )

        summary = summarize_text(extracted_text)

        return {
            "input_type": "file",
            "filename": file.filename,
            "original_word_count": len(extracted_text.split()),
            "summary_word_count": len(summary.split()),
            "summary": summary
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)