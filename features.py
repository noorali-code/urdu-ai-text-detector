"""
Shared Urdu text preprocessing and stylometric feature extraction module.

Matches the final MS thesis implementation exactly:
- Thesis: "Combining Deep Contextual Embeddings and Stylometric Features
  for Interpretable AI-Generated Urdu Text Detection" (Noor Ali, SP24-RCS-006)
- Preprocessing: Unicode NFC + DIGIT_TRANS + CHAR_TRANS + PUNCT_TRANS (Sec. 3.6.2)
- Tokenization: Script-aware regex r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]+|[A-Za-z0-9]+' (Sec. 3.6.1)
- Stopwords: Exact curated 63-word Urdu stopword list (Table 3.4, Cell 80 / Cell 113)
- Stylometric features: 20 MI-selected features (Normalized & Raw); 14 non-punctuation,
  non-digit features (Strict Artifact-Free).
"""

from collections import Counter
import re
import unicodedata
from typing import Dict, List

import numpy as np

# ---------------------------------------------------------------------------
# 1. Unicode, Digit, Character, and Punctuation Normalization (Sec. 3.6.2)
# ---------------------------------------------------------------------------
DIGIT_TRANS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

CHAR_TRANS = str.maketrans({
    "ي": "ی",
    "ى": "ی",
    "ك": "ک",
    "ه": "ہ",
    "ة": "ۃ",
    "ؤ": "و",
    "\u200c": " ",  # ZWNJ -> space
    "\u200d": "",   # ZWJ  -> remove
    "\u200e": "",   # LRM  -> remove
    "\u200f": "",   # RLM  -> remove
    "\ufeff": "",   # BOM  -> remove
    "\u0640": "",   # Tatweel -> remove
})

PUNCT_TRANS = str.maketrans({
    "۔": ".",
    "،": ",",
    "؟": "?",
    "؛": ";",
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "–": "-",
    "—": "-",
    "−": "-",
    "！": "!",
})


def normalize_urdu_text(text: str) -> str:
    """Apply Unicode NFC, digit unification, Perso-Arabic char unification, and ASCII punctuation mapping."""
    t = unicodedata.normalize("NFC", str(text))
    t = t.translate(DIGIT_TRANS).translate(CHAR_TRANS).translate(PUNCT_TRANS)
    return re.sub(r"\s+", " ", t).strip()


def strip_digits_and_punct(norm_text: str) -> str:
    """Strict Artifact-Free ablation: mask digit sequences with NUM and remove Unicode P/S characters."""
    t = re.sub(r"\d+", " NUM ", str(norm_text))
    t = "".join(" " if unicodedata.category(ch)[0] in ("P", "S") else ch for ch in t)
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------------------
# 2. Exact Curated 63-Word Urdu Stopword List (Table 3.4, Cell 80 & Cell 113)
# ---------------------------------------------------------------------------
URDU_STOPWORDS = {
    "اور", "کے", "کی", "کا", "کو", "سے", "میں", "پر", "ہے", "ہیں", "تھا", "تھی", "تھے",
    "ہوں", "ہو", "یہ", "وہ", "اس", "ان", "ایک", "تو", "بھی", "نہیں", "نے", "جو", "کہ",
    "لیے", "لئے", "یا", "اگر", "لیکن", "بلکہ", "جب", "تک", "بعد", "پھر", "اپنے", "اپنی",
    "اپنا", "کیا", "کرتے", "کر", "رہا", "رہی", "رہے", "جس", "جن", "ہر", "بہت", "زیادہ",
    "کم", "تمام", "کسی", "کچھ", "انہیں", "اسے", "انھیں", "انکا", "اسکا", "اسکی", "تاکہ",
    "چونکہ", "لہذا",
}

assert len(URDU_STOPWORDS) == 63, f"Expected 63 stopwords, found {len(URDU_STOPWORDS)}"

TOKEN_PATTERN = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]+|[A-Za-z0-9]+")
SENTENCE_PATTERN = re.compile(r"[۔.!?؟]+")

# ---------------------------------------------------------------------------
# 3. Exact Feature Column Ordering (20 Normalized/Raw, 14 Strict)
# ---------------------------------------------------------------------------
ALL_STYLE_COLS: List[str] = [
    "Sentence_Count",
    "Sentence_Length_Std",
    "Average_Sentence_Length",
    "Full_Stop_Frequency",
    "Median_Sentence_Length",
    "Punctuation_Ratio",
    "Comma_Frequency",
    "Total_Punctuation_Count",
    "Diacritic_Ratio",
    "Sentence_Opening_Diversity",
    "Character_Count",
    "Word_Count",
    "Average_Word_Frequency",
    "Hapax_Legomena_Ratio",
    "Stopword_Ratio",
    "Type_Token_Ratio",
    "Lexical_Density",
    "Word_Length_Std",
    "Exclamation_Mark_Frequency",
    "Digit_Ratio",
]

DROP_IN_STRICT = {
    "Full_Stop_Frequency",
    "Punctuation_Ratio",
    "Comma_Frequency",
    "Total_Punctuation_Count",
    "Exclamation_Mark_Frequency",
    "Digit_Ratio",
}

STRICT_STYLE_COLS: List[str] = [c for c in ALL_STYLE_COLS if c not in DROP_IN_STRICT]
assert len(ALL_STYLE_COLS) == 20
assert len(STRICT_STYLE_COLS) == 14


def extract_stylometric_features(text: str) -> Dict[str, float]:
    """
    Extract the 20 MI-selected Urdu stylometric features from a single paragraph.

    Note: In the Strict Artifact-Free condition (Sec. 3.6.2 & Cell 113), compute this
    on the *normalized* text first (to preserve sentence-boundary segmentation) and then
    slice to STRICT_STYLE_COLS (14 non-punctuation, non-digit features).
    """
    text = str(text)
    tokens = TOKEN_PATTERN.findall(text)
    words = [w for w in tokens if not w.isdigit()]
    sentences = [s.strip() for s in SENTENCE_PATTERN.split(text) if s.strip()]
    if not sentences and text.strip():
        sentences = [text.strip()]

    sent_lens = [len(TOKEN_PATTERN.findall(s)) for s in sentences]
    wc = Counter(words)
    u, n = len(wc), len(words)
    sw = sum(1 for w in words if w in URDU_STOPWORDS)
    punct = sum(1 for ch in text if unicodedata.category(ch).startswith("P"))
    diac = sum(1 for ch in text if unicodedata.category(ch) == "Mn")
    cc = len(text)
    openings = [t[0] for s in sentences if (t := TOKEN_PATTERN.findall(s))]

    return {
        "Sentence_Count": float(len(sentences)),
        "Sentence_Length_Std": float(np.std(sent_lens)) if sent_lens else 0.0,
        "Average_Sentence_Length": float(np.mean(sent_lens)) if sent_lens else 0.0,
        "Full_Stop_Frequency": float(text.count("۔") + text.count(".")),
        "Median_Sentence_Length": float(np.median(sent_lens)) if sent_lens else 0.0,
        "Punctuation_Ratio": float(punct / cc) if cc else 0.0,
        "Comma_Frequency": float(text.count("،") + text.count(",")),
        "Total_Punctuation_Count": float(punct),
        "Diacritic_Ratio": float(diac / cc) if cc else 0.0,
        "Sentence_Opening_Diversity": float(len(set(openings)) / len(openings)) if openings else 0.0,
        "Character_Count": float(cc),
        "Word_Count": float(n),
        "Average_Word_Frequency": float(np.mean(list(wc.values()))) if wc else 0.0,
        "Hapax_Legomena_Ratio": float(sum(1 for c in wc.values() if c == 1) / u) if u else 0.0,
        "Stopword_Ratio": float(sw / n) if n else 0.0,
        "Type_Token_Ratio": float(u / n) if n else 0.0,
        "Lexical_Density": float((n - sw) / n) if n else 0.0,
        "Word_Length_Std": float(np.std([len(w) for w in words])) if words else 0.0,
        "Exclamation_Mark_Frequency": float(text.count("!") + text.count("！")),
        "Digit_Ratio": float(sum(1 for ch in text if ch.isdigit()) / cc) if cc else 0.0,
    }


def preprocess_for_condition(raw_text: str, condition: str):
    """
    Prepare (model_text, style_vector, style_dict, word_count) for one of:
    - 'Normalized'
    - 'Strict_Artifact_Free'
    - 'Raw'
    """
    cleaned = str(raw_text).strip()
    if condition == "Raw":
        style_dict = extract_stylometric_features(cleaned)
        cols = ALL_STYLE_COLS
        model_text = cleaned
    elif condition == "Normalized":
        norm_text = normalize_urdu_text(cleaned)
        style_dict = extract_stylometric_features(norm_text)
        cols = ALL_STYLE_COLS
        model_text = norm_text
    elif condition == "Strict_Artifact_Free":
        norm_text = normalize_urdu_text(cleaned)
        # Preserve sentence boundaries while removing punct/digit features (Cell 113)
        style_dict = extract_stylometric_features(norm_text)
        cols = STRICT_STYLE_COLS
        model_text = strip_digits_and_punct(norm_text)
    else:
        raise ValueError(f"Unknown condition: {condition}")

    style_vec = np.array([[style_dict[c] for c in cols]], dtype=np.float32)
    filtered_dict = {c: style_dict[c] for c in cols}
    return model_text, style_vec, filtered_dict, int(style_dict["Word_Count"])
