"""
AI Text Summarizer
==================
Mini Project for DSBDA (Data Science & Big Data Analytics)
3rd Year Computer Engineering

This app provides two types of text summarization:
1. Extractive - Using NLTK-based NLP techniques
2. Abstractive - Using Groq's LLaMA model (free API)
"""

import streamlit as st
from summarizer import extractive_summarize, abstractive_summarize_groq
import time

# ─── Page Configuration ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Text Summarizer",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=DM+Sans:wght@300;400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    /* Dark background for the app */
    .stApp {
        background: #0d0d0d;
        color: #e8e0d5;
    }

    /* Main header */
    .main-title {
        font-family: 'Playfair Display', serif;
        font-size: 3.2rem;
        font-weight: 700;
        color: #f5e6c8;
        letter-spacing: -1px;
        line-height: 1.1;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1rem;
        color: #7a7065;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        margin-bottom: 2rem;
    }

    /* Card containers */
    .summary-card {
        background: #1a1a1a;
        border: 1px solid #2e2b27;
        border-radius: 12px;
        padding: 1.5rem 1.8rem;
        margin-top: 0.5rem;
    }
    .summary-card h3 {
        font-family: 'Playfair Display', serif;
        font-size: 1.2rem;
        color: #c8a96e;
        margin-bottom: 0.8rem;
        border-bottom: 1px solid #2e2b27;
        padding-bottom: 0.5rem;
    }
    .summary-text {
        font-size: 0.97rem;
        line-height: 1.75;
        color: #cfc8bd;
    }

    /* Stats chips */
    .stats-row {
        display: flex;
        gap: 0.7rem;
        flex-wrap: wrap;
        margin-top: 0.8rem;
    }
    .stat-chip {
        background: #252320;
        border: 1px solid #3a352e;
        border-radius: 20px;
        padding: 0.25rem 0.8rem;
        font-size: 0.78rem;
        color: #8a8075;
    }
    .stat-chip span {
        color: #c8a96e;
        font-weight: 500;
    }

    /* Divider accent */
    .accent-line {
        height: 3px;
        background: linear-gradient(90deg, #c8a96e, transparent);
        border-radius: 2px;
        margin: 1.5rem 0;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: #111111;
        border-right: 1px solid #1f1e1b;
    }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stRadio label {
        color: #cfc8bd !important;
    }

    /* Button */
    .stButton > button {
        background: #c8a96e;
        color: #0d0d0d;
        font-family: 'DM Sans', sans-serif;
        font-weight: 500;
        font-size: 0.95rem;
        border: none;
        border-radius: 8px;
        padding: 0.65rem 2rem;
        transition: all 0.2s ease;
        letter-spacing: 0.02em;
    }
    .stButton > button:hover {
        background: #d4b87a;
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(200,169,110,0.3);
    }

    /* Text area */
    .stTextArea textarea {
        background: #151515 !important;
        color: #e0d8cc !important;
        border: 1px solid #2e2b27 !important;
        border-radius: 8px !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 0.95rem !important;
    }
    .stTextArea textarea:focus {
        border-color: #c8a96e !important;
        box-shadow: 0 0 0 2px rgba(200,169,110,0.15) !important;
    }

    /* Info box */
    .info-box {
        background: #161410;
        border-left: 3px solid #c8a96e;
        border-radius: 0 8px 8px 0;
        padding: 0.8rem 1rem;
        font-size: 0.85rem;
        color: #8a8075;
        margin-bottom: 1rem;
    }

    /* Spinner text */
    .stSpinner > div {
        color: #c8a96e !important;
    }

    /* Hide default streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.markdown("---")

    summary_length = st.radio(
        "Summary Length",
        options=["Short", "Medium", "Long"],
        index=1,
        help="Controls how detailed the summary will be."
    )

    st.markdown("---")
    st.markdown("### 📖 About")
    st.markdown("""
    **AI Text Summarizer**
    Mini Project — DSBDA  
    T.E. Computer Engineering

    **Techniques Used:**
    - Extractive: NLTK TF-IDF scoring
    - Abstractive: Groq LLaMA 3.1 API

    **Libraries:**
    `streamlit` · `nltk` · `groq`
    """)


# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">AI Text Summarizer</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Extractive &amp; Abstractive · Powered by NLP &amp; LLaMA</p>', unsafe_allow_html=True)
st.markdown('<div class="accent-line"></div>', unsafe_allow_html=True)

# ─── Groq API Key Input ───────────────────────────────────────────────────────
st.markdown('<div class="info-box">🔑 Enter your free Groq API key for abstractive summarization. Get one at <strong>console.groq.com</strong></div>', unsafe_allow_html=True)
groq_api_key = st.text_input(
    "Groq API Key",
    type="password",
    placeholder="gsk_...",
    label_visibility="collapsed"
)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Text Input ───────────────────────────────────────────────────────────────
input_text = st.text_area(
    "Paste your text below",
    height=220,
    placeholder="Paste or type any long paragraph, article, or document here...",
    label_visibility="visible"
)

col1, col2, col3 = st.columns([1, 1.5, 1])
with col2:
    summarize_btn = st.button("✦ Generate Summary", use_container_width=True)


# ─── Length Config ────────────────────────────────────────────────────────────
LENGTH_CONFIG = {
    "Short":  {"extractive_ratio": 0.2, "max_tokens": 120, "label": "~20% of original"},
    "Medium": {"extractive_ratio": 0.35, "max_tokens": 220, "label": "~35% of original"},
    "Long":   {"extractive_ratio": 0.5,  "max_tokens": 350, "label": "~50% of original"},
}


# ─── Helper: word count ───────────────────────────────────────────────────────
def word_count(text):
    return len(text.split())


def count_sentences(text):
    import re
    sentences = re.split(r'[.!?]+', text)
    return len([s for s in sentences if s.strip()])


# ─── Main Logic ───────────────────────────────────────────────────────────────
if summarize_btn:
    if not input_text.strip():
        st.warning("⚠️ Please enter some text to summarize.")
    elif word_count(input_text) < 30:
        st.warning("⚠️ Text is too short. Please enter at least 30 words.")
    else:
        cfg = LENGTH_CONFIG[summary_length]
        orig_words = word_count(input_text)
        orig_sents = count_sentences(input_text)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="stats-row">
            <div class="stat-chip">Original Words: <span>{orig_words}</span></div>
            <div class="stat-chip">Original Sentences: <span>{orig_sents}</span></div>
            <div class="stat-chip">Summary Mode: <span>{summary_length} — {cfg['label']}</span></div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        col_left, col_right = st.columns(2, gap="medium")

        # ── Extractive Summary ────────────────────────────────────────────────
        with col_left:
            with st.spinner("Computing extractive summary..."):
                ext_summary = extractive_summarize(input_text, ratio=cfg["extractive_ratio"])
                time.sleep(0.3)  # brief pause for UX polish

            ext_words = word_count(ext_summary)
            compression = round((1 - ext_words / orig_words) * 100)

            st.markdown(f"""
            <div class="summary-card">
                <h3>🔍 Extractive Summary</h3>
                <p class="summary-text">{ext_summary}</p>
                <div class="stats-row">
                    <div class="stat-chip">Words: <span>{ext_words}</span></div>
                    <div class="stat-chip">Compression: <span>{compression}%</span></div>
                    <div class="stat-chip">Method: <span>NLTK TF-IDF</span></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ── Abstractive Summary ───────────────────────────────────────────────
        with col_right:
            if not groq_api_key.strip():
                st.markdown("""
                <div class="summary-card">
                    <h3>✨ Abstractive Summary</h3>
                    <p class="summary-text" style="color:#5a5550;">
                        Enter a Groq API key in the field above to enable AI-powered abstractive summarization.
                        <br><br>Get a free key at <strong style="color:#c8a96e;">console.groq.com</strong>
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                with st.spinner("Generating abstractive summary via LLaMA..."):
                    abs_summary, error = abstractive_summarize_groq(
                        input_text,
                        api_key=groq_api_key,
                        max_tokens=cfg["max_tokens"],
                        length_label=summary_length.lower()
                    )

                if error:
                    st.markdown(f"""
                    <div class="summary-card">
                        <h3>✨ Abstractive Summary</h3>
                        <p class="summary-text" style="color:#c06060;">❌ Error: {error}</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    abs_words = word_count(abs_summary)
                    compression_abs = round((1 - abs_words / orig_words) * 100)
                    st.markdown(f"""
                    <div class="summary-card">
                        <h3>✨ Abstractive Summary</h3>
                        <p class="summary-text">{abs_summary}</p>
                        <div class="stats-row">
                            <div class="stat-chip">Words: <span>{abs_words}</span></div>
                            <div class="stat-chip">Compression: <span>{compression_abs}%</span></div>
                            <div class="stat-chip">Model: <span>LLaMA 3.1 via Groq</span></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
