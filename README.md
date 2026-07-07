# AI-Powered Text Summarization API

This project is an AI-powered text summarization system developed using a fine-tuned T5 Transformer model and FastAPI. The system can generate abstractive summaries from long text, PDF files, DOCX documents, and TXT files.

The model was fine-tuned on the BillSum dataset using Hugging Face Transformers and PyTorch. After training, the model and tokenizer were saved and integrated into a FastAPI backend for real-time summarization.

---

## Project Overview

Text summarization is a Natural Language Processing task where a long document or article is converted into a shorter version while preserving the main meaning.

This project uses **abstractive summarization**, which means the model generates a new summary in its own words instead of only selecting sentences from the original text.

### Example

Input text:

```text
Artificial intelligence is transforming healthcare, education, and business by improving decision-making, automating repetitive tasks, and enabling new forms of communication.
```

Generated summary:

```text
Artificial intelligence is improving healthcare, education, and business through automation and better decision-making.
```

---

## Features

- Abstractive text summarization
- Fine-tuned T5-small Transformer model
- FastAPI-based REST API
- Supports direct text summarization
- Supports PDF file summarization
- Supports DOCX file summarization
- Supports TXT file summarization
- Chunk-based summarization for long documents
- Returns original word count and summary word count
- Interactive API testing using Swagger UI
- Model files loaded locally from the `models/` folder

---

## Technologies Used

- Python
- FastAPI
- Uvicorn
- PyTorch
- Hugging Face Transformers
- T5-small
- BillSum Dataset
- ROUGE Evaluation
- pypdf
- python-docx
- Git LFS

---

## Machine Learning Concepts Used

### 1. Text Summarization

Text summarization is the process of generating a short and meaningful version of a long text document.

There are two main types of summarization:

#### Extractive Summarization

Extractive summarization selects important sentences directly from the original document.

Example:

```text
Original text:
AI is used in healthcare. AI helps doctors. AI is also used in education.

Extractive summary:
AI is used in healthcare. AI is also used in education.
```

#### Abstractive Summarization

Abstractive summarization generates a new summary using new words and sentence structure.

Example:

```text
Original text:
AI is used in hospitals to help doctors detect diseases and analyze medical images.

Abstractive summary:
AI improves healthcare by supporting disease detection and medical image analysis.
```

This project uses **abstractive summarization**.

---

### 2. T5 Model

T5 stands for:

```text
Text-To-Text Transfer Transformer
```

T5 is a Transformer-based model developed for text-to-text tasks. It takes text as input and produces text as output.

For this project:

```text
Input:
summarize: long article

Output:
short summary
```

The model used in this project is:

```text
google-t5/t5-small
```

T5 is suitable for summarization because it is a sequence-to-sequence model with an encoder and decoder.

---

### 3. Fine-Tuning

Fine-tuning means taking a pre-trained model and training it further on a specific dataset.

In this project, the T5-small model was not trained from scratch. Instead, a pre-trained T5-small model was fine-tuned on the BillSum dataset.

Training from scratch requires:

```text
Huge dataset
High GPU power
Long training time
Large computational cost
```

Fine-tuning is better because the model already understands general language and only needs to learn the specific summarization task.

---

### 4. Tokenization

Machine learning models do not directly understand human language. They understand numbers.

Tokenization is the process of converting text into tokens and numerical IDs.

Example:

```text
Text:
AI is useful.

Tokens:
["AI", "is", "useful", "."]

Token IDs:
[783, 19, 816, 5]
```

In this project:

```text
Article text → Tokenizer → Token IDs → T5 model
```

Both the input article and target summary are tokenized before training.

---

### 5. Sequence-to-Sequence Learning

Sequence-to-sequence learning means the model takes one sequence as input and generates another sequence as output.

For this project:

```text
Input sequence:
Long article

Output sequence:
Short summary
```

T5 is a Seq2Seq model because it has:

```text
Encoder:
Reads and understands the input article.

Decoder:
Generates the output summary.
```

---

### 6. ROUGE Evaluation

ROUGE is used to evaluate the quality of generated summaries.

It compares the model-generated summary with the human-written reference summary.

The main ROUGE scores are:

#### ROUGE-1

Measures overlap of individual words.

#### ROUGE-2

Measures overlap of two-word phrases.

#### ROUGE-L

Measures the longest common word sequence between the generated summary and the reference summary.

This project used ROUGE scores to evaluate summarization quality.

---

### 7. `model.generate()`

After training, the model creates summaries using:

```python
model.generate()
```

This function generates the output summary token by token.

The generation process is:

```text
Input article
→ Tokenizer converts text to token IDs
→ T5 encoder understands the input
→ T5 decoder generates summary token IDs
→ Tokenizer decodes token IDs into readable summary
```

Important generation parameters used:

```python
max_length=150
min_length=40
num_beams=4
length_penalty=2.0
early_stopping=True
```

---

### 8. Model and Tokenizer Saving

Both the model and tokenizer are saved after training.

The model stores:

```text
Model architecture
Fine-tuned weights
Configuration
Generation settings
```

The tokenizer stores:

```text
Vocabulary
Tokenization rules
Text-to-ID mapping
ID-to-text mapping
Special tokens
```

Both are required for deployment.

Without the tokenizer, the model cannot correctly convert input text into token IDs.

Without the model, there is no trained summarization capability.

---

## Dataset Used

The model was trained on the **BillSum dataset**.

BillSum is a summarization dataset containing long legal bills and their human-written summaries.

The important dataset columns are:

```text
text      → long document
summary   → reference summary
```

The model learns this mapping:

```text
Long document → Short summary
```

---

## Model Training Workflow

The model training process followed these steps:

```text
Load dataset
→ Split training and evaluation data
→ Add "summarize:" prefix
→ Tokenize article text
→ Tokenize target summaries
→ Fine-tune T5-small model
→ Evaluate using ROUGE
→ Save trained model and tokenizer
→ Test model on new article
```

---

## Training Details

Base model:

```text
google-t5/t5-small
```

Dataset:

```text
BillSum
```

Training approach:

```text
Transfer learning / Fine-tuning
```

Task type:

```text
Abstractive text summarization
```

Frameworks:

```text
Hugging Face Transformers
PyTorch
Datasets
Evaluate
```

Input format:

```text
summarize: <article text>
```

Output format:

```text
Generated summary
```

---

## Evaluation Results

The trained model achieved the following evaluation results:

| Metric | Score |
|---|---:|
| Validation Loss | 2.3220 |
| ROUGE-1 | 44.8763 |
| ROUGE-2 | 25.1438 |
| ROUGE-L | 35.2354 |
| ROUGE-Lsum | 35.2178 |
| Generated Length | 120.36 |

These results show that the fine-tuned T5 model learned to generate meaningful summaries from long documents.

---

## Model Files

The trained model is stored inside the `models/` folder.

```text
models/
├── config.json
├── generation_config.json
├── model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── training_args.bin
```

### File Explanation

| File | Purpose |
|---|---|
| `config.json` | Stores model architecture and configuration |
| `generation_config.json` | Stores text generation settings |
| `model.safetensors` | Stores the trained model weights |
| `tokenizer.json` | Stores tokenizer vocabulary and rules |
| `tokenizer_config.json` | Stores tokenizer configuration |
| `training_args.bin` | Stores training arguments used during fine-tuning |

---

## FastAPI Backend

The project uses FastAPI to serve the summarization model through REST APIs.

FastAPI loads the trained model and tokenizer from the local `models/` folder.

The backend supports:

```text
Text input
PDF upload
DOCX upload
TXT upload
```

---

## API Endpoints

### Home Route

```http
GET /
```

Returns API status, model information, supported routes, and supported file types.

---

### Summarize Text

```http
POST /summarize-text
```

This endpoint summarizes direct text input.

Example request:

```json
{
  "text": "Artificial intelligence is transforming healthcare, education, and business by improving decision-making and automating repetitive tasks.",
  "max_summary_length": 100,
  "min_summary_length": 30
}
```

Example response:

```json
{
  "input_type": "text",
  "original_word_count": 25,
  "summary_word_count": 15,
  "summary": "Artificial intelligence is improving multiple industries through automation and better decision-making."
}
```

---

### Summarize File

```http
POST /summarize-file
```

This endpoint summarizes uploaded files.

Supported file types:

```text
PDF
DOCX
TXT
```

Example response:

```json
{
  "input_type": "file",
  "filename": "document.pdf",
  "original_word_count": 1200,
  "summary_word_count": 180,
  "summary": "Generated summary of the uploaded document."
}
```

---

## Text Extraction from Files

The system extracts text from uploaded files before summarization.

### PDF Extraction

PDF text is extracted using:

```text
pypdf
```

This works for text-based PDFs.

Scanned PDFs may not work because they contain images instead of selectable text.

### DOCX Extraction

DOCX text is extracted using:

```text
python-docx
```

### TXT Extraction

TXT files are read directly using Python file handling.

---

## Long Document Handling

T5 has an input token limit, so very long documents cannot be passed to the model at once.

To solve this, the project uses chunk-based summarization.

The process is:

```text
Long document
→ Split into smaller chunks
→ Summarize each chunk
→ Combine chunk summaries
→ Return final summary
```

This allows the API to summarize longer documents such as PDFs and reports.

---

## Project Structure

```text
text-summarization-fastapi/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .gitattributes
│
└── models/
    ├── config.json
    ├── generation_config.json
    ├── model.safetensors
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── training_args.bin
```

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/12788721/text-summarization-fastapi.git
cd text-summarization-fastapi
```

---

### 2. Create Virtual Environment

```bash
python -m venv venv
```

---

### 3. Activate Virtual Environment

For Windows PowerShell:

```bash
venv\Scripts\Activate.ps1
```

For Windows CMD:

```bash
venv\Scripts\activate.bat
```

---

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 5. Run FastAPI Server

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

---

### 6. Open API Documentation

Open this URL in your browser:

```text
http://127.0.0.1:8000/docs
```

Swagger UI will open, where you can test the API endpoints.

---

## Requirements

The project uses the following Python packages:

```text
fastapi
uvicorn
torch
transformers
sentencepiece
python-multipart
pypdf
python-docx
safetensors
```

---

## Example Usage

### Summarizing Text

1. Open:

```text
http://127.0.0.1:8000/docs
```

2. Go to:

```text
POST /summarize-text
```

3. Click:

```text
Try it out
```

4. Add your text and execute the request.

---

### Summarizing a File

1. Open:

```text
http://127.0.0.1:8000/docs
```

2. Go to:

```text
POST /summarize-file
```

3. Click:

```text
Try it out
```

4. Upload a PDF, DOCX, or TXT file.

5. Execute the request.

---

## Limitations

- The model runs slowly on CPU compared to GPU.
- Very large documents may take more time to summarize.
- Scanned PDFs are not supported unless OCR is added.
- The current model is based on T5-small, so larger models may produce better summaries.
- The model was fine-tuned on BillSum, so it may perform best on formal document-style text.

---

## Future Improvements

- Add frontend using Streamlit or React
- Add OCR support for scanned PDFs
- Add summary length selection in the frontend
- Add support for multiple languages
- Add user authentication
- Deploy API on cloud platforms
- Fine-tune larger models such as T5-base or BART
- Add database support for storing summaries
- Add download option for generated summaries

---

## Skills Demonstrated

This project demonstrates practical knowledge of:

```text
Natural Language Processing
Text Summarization
Abstractive Summarization
Transformer Models
T5
Fine-Tuning
Tokenization
Sequence-to-Sequence Learning
ROUGE Evaluation
PyTorch
Hugging Face Transformers
FastAPI
REST API Development
PDF/DOCX Text Extraction
Model Deployment
Git and GitHub
```

---

## Author

**Abdul Ahad**

AI & Machine Learning Engineer  
Lahore, Pakistan

---

## Project Status

Completed initial version.

The model has been trained, evaluated, saved, integrated with FastAPI, and uploaded to GitHub.
