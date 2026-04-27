# 📝 AI Text Summarizer
**Mini Project — DSBDA | T.E. Computer Engineering**

A Streamlit web app that summarizes text using two approaches:
- **Extractive** — selects the most important sentences using TF-IDF (NLTK, no GPU needed)
- **Abstractive** — rewrites a fluent summary using Groq's free LLaMA 3.1 API

---

## 📁 Folder Structure

```
ai_text_summarizer/
│
├── app.py              # Main Streamlit UI
├── summarizer.py       # Extractive (NLTK) + Abstractive (Groq) logic
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## ⚙️ Setup Guide (Step-by-Step)

### Step 1 — Prerequisites
Make sure you have **Python 3.9+** installed.
```bash
python --version
```

---

### Step 2 — Create & Activate a Virtual Environment
```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate
```

---

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

---

### Step 4 — Get a Free Groq API Key
1. Go to **https://console.groq.com**
2. Sign up (free) → go to **API Keys**
3. Click **Create API Key**
4. Copy the key (starts with `gsk_...`)

> The Groq free tier gives you generous rate limits — perfect for a mini project.

---

### Step 5 — Run the App
```bash
streamlit run app.py
```

The browser will open automatically at `http://localhost:8501`

---

## 🖥️ How to Use

1. Paste any long text into the input box
2. Enter your **Groq API key** in the key field
3. Choose a **Summary Length** from the sidebar (Short / Medium / Long)
4. Click **✦ Generate Summary**
5. See both **Extractive** and **Abstractive** summaries side-by-side

---

## 🔍 How It Works

### Extractive Summarization (NLTK TF-IDF)
1. Split text into sentences using `nltk.sent_tokenize`
2. Remove stopwords and punctuation from each sentence
3. Compute **TF** (term frequency) per sentence
4. Compute **IDF** (inverse document frequency) across all sentences
5. Score each sentence by summing its word-level TF-IDF values
6. Select top-N scoring sentences and return them in original order

### Abstractive Summarization (Groq LLaMA)
1. Send the input text to Groq's API with a carefully crafted prompt
2. The `llama-3.1-8b-instant` model generates a new, fluent summary
3. Length hint (short/medium/long) is embedded in the prompt

---

## 📊 Features

| Feature | Details |
|---|---|
| Extractive Summary | NLTK TF-IDF, no API required |
| Abstractive Summary | Groq LLaMA 3.1 (free API) |
| Summary Length | Short / Medium / Long |
| Word Count | Original + Summary |
| Compression % | How much was reduced |
| Dark UI | Custom-designed Streamlit theme |

---

## 🛠️ Tech Stack

| Component | Library |
|---|---|
| Web UI | Streamlit |
| NLP Tokenization | NLTK |
| LLM Inference | Groq Python SDK |
| Language Model | LLaMA 3.1 8B (via Groq) |

---

## 📌 Notes

- The **extractive** method works 100% offline — no API key needed
- The **abstractive** method needs a Groq key (free, no credit card)
- NLTK data (`punkt`, `stopwords`) is auto-downloaded on first run
- Tested on Python 3.10 and 3.11

---

## 👨‍💻 Project Info

**Subject**: DSBDA (Data Science & Big Data Analytics)  
**Year**: T.E. Computer Engineering  
**Type**: Mini Project
