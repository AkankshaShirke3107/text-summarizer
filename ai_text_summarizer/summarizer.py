"""
summarizer.py
=============
Core summarization logic for AI Text Summarizer.

Contains:
    - extractive_summarize()  : NLTK-based sentence scoring using TF-IDF
    - abstractive_summarize_groq() : Groq LLaMA API-based abstractive summary
"""

import re
import math
from collections import Counter

# ─── NLTK Setup ───────────────────────────────────────────────────────────────
import nltk

# Download required NLTK data silently on first run
for pkg in ["punkt", "stopwords", "punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}" if pkg != "stopwords" else f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

STOP_WORDS = set(stopwords.words("english"))


# ─── Extractive Summarizer ────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Remove extra whitespace and normalize the text."""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def tokenize_words(sentence: str) -> list[str]:
    """
    Tokenize a sentence into lowercase words,
    removing punctuation and stopwords.
    """
    words = word_tokenize(sentence.lower())
    # Keep only alphabetic tokens that aren't stopwords
    return [w for w in words if w.isalpha() and w not in STOP_WORDS]


def compute_tf(word_list: list[str]) -> dict:
    """
    Compute Term Frequency (TF) for a list of words.
    TF(word) = count(word) / total_words
    """
    tf = {}
    total = len(word_list) if word_list else 1
    freq = Counter(word_list)
    for word, count in freq.items():
        tf[word] = count / total
    return tf


def compute_idf(sentences: list[list[str]]) -> dict:
    """
    Compute Inverse Document Frequency (IDF) across all sentences.
    IDF(word) = log(total_sentences / sentences_containing_word)
    Here each sentence is treated as a 'document'.
    """
    total_sents = len(sentences)
    idf = {}
    all_words = set(w for sent in sentences for w in sent)

    for word in all_words:
        # Count how many sentences contain this word
        doc_count = sum(1 for sent in sentences if word in sent)
        idf[word] = math.log((total_sents + 1) / (doc_count + 1)) + 1  # smoothed

    return idf


def score_sentences(sentences: list[str]) -> dict:
    """
    Score each sentence using TF-IDF.
    Higher score → more important sentence.
    Returns a dict mapping sentence → score.
    """
    # Tokenize all sentences
    tokenized = [tokenize_words(s) for s in sentences]

    # Compute IDF across all sentences
    idf = compute_idf(tokenized)

    scores = {}
    for i, sentence in enumerate(sentences):
        words = tokenized[i]
        if not words:
            scores[sentence] = 0
            continue

        # Compute TF for this sentence
        tf = compute_tf(words)

        # TF-IDF score = sum of tf*idf for each word
        tfidf_score = sum(tf[w] * idf.get(w, 1) for w in tf)
        scores[sentence] = tfidf_score

    return scores


def extractive_summarize(text: str, ratio: float = 0.35) -> str:
    """
    Extractive summarization using TF-IDF sentence scoring.

    Parameters:
        text  : Input text string.
        ratio : Fraction of sentences to include (0.0–1.0).

    Returns:
        A string containing the top-scoring sentences in original order.
    """
    text = clean_text(text)

    # Split text into sentences
    sentences = sent_tokenize(text)

    if len(sentences) <= 2:
        return text  # Too short to summarize; return as-is

    # Determine how many sentences to keep
    num_sentences = max(1, math.ceil(len(sentences) * ratio))
    num_sentences = min(num_sentences, len(sentences))

    # Score all sentences
    scores = score_sentences(sentences)

    # Pick top-N sentences by score
    top_sentences = sorted(scores, key=scores.get, reverse=True)[:num_sentences]

    # Restore original order (so the summary reads naturally)
    ordered = [s for s in sentences if s in top_sentences]

    return " ".join(ordered)


# ─── Abstractive Summarizer (Groq API) ────────────────────────────────────────

def abstractive_summarize_groq(
    text: str,
    api_key: str,
    max_tokens: int = 220,
    length_label: str = "medium"
) -> tuple[str, str | None]:
    """
    Abstractive summarization using Groq's free LLaMA 3.1 API.

    Parameters:
        text         : Input text to summarize.
        api_key      : Groq API key (get free at console.groq.com).
        max_tokens   : Max tokens for the generated summary.
        length_label : 'short' | 'medium' | 'long' — hints for the model.

    Returns:
        (summary, error) — error is None on success, string on failure.
    """
    try:
        from groq import Groq
    except ImportError:
        return "", "groq package not installed. Run: pip install groq"

    # Build a length-aware prompt
    length_instructions = {
        "short":  "in 2-3 concise sentences",
        "medium": "in a short paragraph (4-6 sentences)",
        "long":   "in a detailed paragraph (7-10 sentences)",
    }
    length_hint = length_instructions.get(length_label, "in a short paragraph")

    prompt = f"""You are an expert text summarizer. Summarize the following text {length_hint}.
Write in clear, fluent English. Do not add information that isn't in the original text.
Only output the summary — no preamble, no labels, no extra commentary.

TEXT:
{text}

SUMMARY:"""

    try:
        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",   # Free, fast Groq model
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant that summarizes text accurately and concisely."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=max_tokens,
            temperature=0.4,   # Low temperature = more factual, less creative
        )

        summary = response.choices[0].message.content.strip()
        return summary, None

    except Exception as e:
        # Return a user-friendly error message
        error_msg = str(e)
        if "auth" in error_msg.lower() or "api_key" in error_msg.lower():
            return "", "Invalid API key. Please check your Groq API key."
        elif "rate" in error_msg.lower():
            return "", "Rate limit reached. Wait a moment and try again."
        else:
            return "", f"API error: {error_msg[:120]}"
