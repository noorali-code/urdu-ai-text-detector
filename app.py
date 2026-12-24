"""
Gradio Web Application for AI-Generated Urdu Text Detection.
Ready for Hugging Face Spaces (CPU Basic — Free Tier) and local execution.

Thesis: "Combining Deep Contextual Embeddings and Stylometric Features for
Interpretable AI-Generated Urdu Text Detection"
Author: Noor Ali (CIIT/SP24-RCS-006/ISB), COMSATS University Islamabad
Supervisor: Dr. Zobia Rehman | Co-Supervisor: Mr. Tanveer Ahmed
"""

import os
from functools import lru_cache
from typing import Dict, Tuple

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, hstack
from transformers import AutoModel, AutoTokenizer

from features import preprocess_for_condition

# ---------------------------------------------------------------------------
# 1. Configuration & Startup Artifact Check
# ---------------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(APP_DIR, "artifacts")
MODEL_ID = "google-bert/bert-base-multilingual-cased"
MAX_LENGTH = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODE_OPTIONS = [
    ("Normalized (Recommended — DAC)", "Normalized"),
    ("Strict Artifact-Free (No Punctuation / Masked Digits)", "Strict_Artifact_Free"),
    ("Original (Raw Benchmark)", "Raw"),
]
MODE_MAP: Dict[str, str] = {label: key for label, key in MODE_OPTIONS}

CLASSIFIER_OPTIONS = [
    "Logistic Regression (Primary)",
    "Linear SVM",
]

# Illustrative paragraph excerpts from Thesis Table 3.1 (p. 22, UHAT corpus)
DEMO_EXAMPLES = [
    [
        "اسلامی حکومت اگر چہ کہنے کو اورنگ زیب عالمگیر کی وفات (۱۷۰۷ء) کے انیسویں قائم رہی لیکن در اصل حکومت اور امرا دونوں کی طاقت اور سطوت اٹھارہویں صدی کے وسط تک ختم ہو چکی تھی۔",
        "Normalized (Recommended — DAC)",
        "Logistic Regression (Primary)",
    ],
    [
        "اورنگ زیب کی موت (1707ء) کے بعد، بھلے ہی مسلمانوں کی حکومت قائم رہی، لیکن اٹھارویں صدی کے وسط تک حکومت اور امیر دونوں کی طاقت کمزور ہو گئی تھی۔",
        "Normalized (Recommended — DAC)",
        "Logistic Regression (Primary)",
    ],
]

REFERENCE_METRICS_MD = """
### Verified Held-Out Test Benchmark (`n = 719`, Stratified 80:20, `random_state = 42`)

| Condition | Classifier | Macro-F1 | Accuracy | Confusion Matrix `(TN, FP, FN, TP)` |
| :--- | :--- | :---: | :---: | :---: |
| **Normalized (Recommended — DAC)** | Logistic Regression *(Primary)* | **0.9082** | 0.9082 | `(324, 35, 31, 329)` |
| **Normalized (Recommended — DAC)** | Linear SVM (`C = 1.0`) | **0.9082** | 0.9082 | `(326, 33, 33, 327)` |
| **Strict Artifact-Free** | Logistic Regression *(Primary)* | **0.8665** | 0.8665 | `(315, 44, 52, 308)` |
| **Strict Artifact-Free** | Linear SVM (`C = 1.0`) | **0.8706** | 0.8707 | `(317, 42, 51, 309)` |
| **Original (Raw)** | Logistic Regression *(Primary)* | **0.9207*** | 0.9207 | `(333, 26, 31, 329)` |
| **Original (Raw)** | Linear SVM (`C = 0.5`) | **0.9263** | 0.9263 | `(332, 27, 26, 334)` |

*\\*Original thesis Table 4.10 Primary LR = `0.9207`; matched raw rerun check with the exact 63-word stopword list may read slightly different (`~0.9249`).*
"""


def available_artifacts() -> Dict[str, str]:
    found = {}
    for _, key in MODE_OPTIONS:
        path = os.path.join(ARTIFACTS_DIR, f"{key}.joblib")
        if os.path.exists(path):
            found[key] = path
    return found


@lru_cache(maxsize=1)
def load_mbert():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(DEVICE)
    model.eval()
    return tokenizer, model


@lru_cache(maxsize=3)
def load_bundle(condition: str):
    path = os.path.join(ARTIFACTS_DIR, f"{condition}.joblib")
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def extract_mbert_embedding(text: str) -> Tuple[np.ndarray, int, bool]:
    tokenizer, model = load_mbert()
    raw_len = len(tokenizer(text, truncation=False, add_special_tokens=True)["input_ids"])
    truncated = raw_len > MAX_LENGTH
    enc = tokenizer(
        [text],
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    ).to(DEVICE)
    with torch.inference_mode():
        out = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        emb = ((out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)).cpu().numpy().astype(np.float32)
    return emb, raw_len, truncated


def predict_paragraph(raw_text: str, mode_label: str, classifier_name: str):
    if not raw_text or not raw_text.strip():
        return (
            "Please enter an Urdu paragraph to analyze.",
            "",
            pd.DataFrame(columns=["Stylometric Feature", "Value"]),
        )

    condition = MODE_MAP.get(mode_label, "Normalized")
    bundle = load_bundle(condition)
    if bundle is None:
        setup_msg = (
            f"### Model Artifact Not Found: `artifacts/{condition}.joblib`\n\n"
            "Please generate your trained `.joblib` artifacts once in Google Colab using "
            "`01_export_artifacts_colab.py`, then upload the `artifacts/` folder beside `app.py` "
            "and restart this Space."
        )
        return setup_msg, "", pd.DataFrame(columns=["Stylometric Feature", "Value"])

    # 1. Preprocess & extract stylometric features (exact thesis pipeline)
    model_text, style_vec, style_dict, word_count = preprocess_for_condition(raw_text, condition)
    if not model_text.strip():
        return (
            "Input text became empty after preprocessing. Please enter a valid Urdu paragraph.",
            "",
            pd.DataFrame(columns=["Stylometric Feature", "Value"]),
        )

    # 2. Extract frozen mBERT embedding (max_length = 256)
    emb_raw, raw_tokens, was_truncated = extract_mbert_embedding(model_text)

    # 3. Transform modalities using training-fitted objects
    s_scaled = bundle["scaler"].transform(style_vec).astype(np.float32)
    e_pca = bundle["pca"].transform(emb_raw).astype(np.float32)
    w_tf = bundle["word_vec"].transform([model_text])
    c_tf = bundle["char_vec"].transform([model_text])
    H = hstack([csr_matrix(s_scaled), csr_matrix(e_pca), w_tf, c_tf]).tocsr()

    # 4. Run selected classifier
    if classifier_name.startswith("Logistic Regression"):
        clf = bundle["lr"]
        pred = int(clf.predict(H)[0])
        probs = clf.predict_proba(H)[0]
        p_human, p_ai = float(probs[0]), float(probs[1])
        label_str = "AI-Generated (Label 1)" if pred == 1 else "Human-Written (Label 0)"
        score_md = (
            f"### Prediction: **{label_str}**\n\n"
            f"- **Human-Written Probability:** `{p_human * 100:.2f}%`\n"
            f"- **AI-Generated Probability:** `{p_ai * 100:.2f}%`\n"
            f"- **Model:** Hybrid Logistic Regression (`C=1.0`, `lbfgs`)\n"
            f"- **Condition:** `{condition}` ({bundle['hybrid_dims']:,} hybrid features | "
            f"PCA retained `{bundle['pca_var']:.2f}%` variance)"
        )
    else:
        clf = bundle["svm"]
        pred = int(clf.predict(H)[0])
        margin = float(clf.decision_function(H)[0])
        label_str = "AI-Generated (Label 1)" if pred == 1 else "Human-Written (Label 0)"
        score_md = (
            f"### Prediction: **{label_str}**\n\n"
            f"- **Linear SVM Decision Score:** `{margin:+.4f}` "
            f"*(positive → AI-Generated, negative → Human-Written)*\n"
            f"- **Model:** Hybrid Linear SVM (`C={bundle['svm_c']}`, margin-based — does not output calibrated probabilities)\n"
            f"- **Condition:** `{condition}` ({bundle['hybrid_dims']:,} hybrid features | "
            f"PCA retained `{bundle['pca_var']:.2f}%` variance)"
        )

    # 5. Honest input-length diagnostics & warnings (Thesis Sec. 3.4 & Sec. 5.2)
    notes = [
        f"**Lexical Word Count:** `{word_count}` words &nbsp;|&nbsp; "
        f"**mBERT Subword Tokens:** `{raw_tokens}` *(max `{MAX_LENGTH}`)*"
    ]
    if word_count < 40:
        notes.append(
            "> **Short-Text Warning:** This input has fewer than 40 words. The detector was trained on "
            "UHAT paragraphs averaging **~165–198 words**; stylometric ratios (TTR, sentence variance, "
            "stopword ratio) are less reliable on very short snippets."
        )
    if was_truncated:
        notes.append(
            f"> **Truncation Notice:** Input exceeded `{MAX_LENGTH}` mBERT subword tokens and was "
            f"truncated to the first `{MAX_LENGTH}` tokens for the mBERT branch (matching thesis Sec. 3.7.2)."
        )

    # 6. Stylometric feature table
    rows = [{"Stylometric Feature": k, "Value": round(float(v), 6)} for k, v in style_dict.items()]
    style_df = pd.DataFrame(rows)

    return score_md, "\n\n".join(notes), style_df


# ---------------------------------------------------------------------------
# 2. Gradio Interface (RTL Urdu Support)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
.urdu-input textarea {
    direction: rtl !important;
    text-align: right !important;
    font-family: "Noto Nastaliq Urdu", "Jameel Noori Nastaleeq", "Segoe UI", Tahoma, sans-serif !important;
    font-size: 1.08rem !important;
    line-height: 2.0 !important;
}
"""

found_map = available_artifacts()
if found_map:
    status_banner = (
        f"**Loaded Conditions:** {', '.join(f'`{k}`' for k in found_map)} "
        f"&nbsp;|&nbsp; **Device:** `{DEVICE}` &nbsp;|&nbsp; **Backbone:** `{MODEL_ID}`"
    )
else:
    status_banner = (
        "**Setup Pending:** No `.joblib` model files found in `artifacts/` yet. "
        "Run `01_export_artifacts_colab.py` once in Google Colab and upload the generated "
        "`artifacts/` folder to enable live predictions."
    )

with gr.Blocks(title="AI-Generated Urdu Text Detector (Noor Ali — MS Thesis)", css=CUSTOM_CSS) as demo:
    gr.Markdown(
        "# AI-Generated Urdu Text Detector\n"
        "**Combining Deep Contextual Embeddings (mBERT + PCA) and Stylometric Features with Word/Character TF-IDF**\n\n"
        "*MS Computer Science Thesis — Noor Ali (`CIIT/SP24-RCS-006/ISB`), COMSATS University Islamabad*  \n"
        "*Supervisor: Dr. Zobia Rehman &nbsp;|&nbsp; Co-Supervisor: Mr. Tanveer Ahmed*\n\n"
        f"{status_banner}"
    )

    with gr.Row():
        with gr.Column(scale=3):
            urdu_box = gr.Textbox(
                label="Urdu Paragraph Input (اردو پیراگراف درج کریں)",
                placeholder="یہاں مکمل اردو پیراگراف پیسٹ کریں (بہتر نتائج کے لیے 40 سے زیادہ الفاظ)...",
                lines=7,
                elem_classes=["urdu-input"],
            )
            with gr.Row():
                mode_radio = gr.Radio(
                    choices=[lbl for lbl, _ in MODE_OPTIONS],
                    value=MODE_OPTIONS[0][0],
                    label="Preprocessing Mode",
                )
                clf_radio = gr.Radio(
                    choices=CLASSIFIER_OPTIONS,
                    value=CLASSIFIER_OPTIONS[0],
                    label="Classifier",
                )
            with gr.Row():
                analyze_btn = gr.Button("Analyze Paragraph", variant="primary")
                clear_btn = gr.ClearButton([urdu_box], value="Clear")

        with gr.Column(scale=2):
            result_md = gr.Markdown(label="Prediction Result", value="Enter an Urdu paragraph and click **Analyze Paragraph**.")
            diag_md = gr.Markdown(label="Diagnostics")

    with gr.Accordion("Extracted Stylometric Features (Exact Thesis Features)", open=True):
        style_table = gr.Dataframe(
            headers=["Stylometric Feature", "Value"],
            interactive=False,
            wrap=True,
        )

    gr.Examples(
        examples=DEMO_EXAMPLES,
        inputs=[urdu_box, mode_radio, clf_radio],
        label="Illustrative UHAT Excerpts (Thesis Table 3.1, p. 22 — short excerpts; paste full paragraphs for best reliability)",
    )

    with gr.Accordion("Verified Thesis Results & Honest Scope Notes", open=False):
        gr.Markdown(REFERENCE_METRICS_MD)
        gr.Markdown(
            "### Scope & Limitations\n"
            "- Trained and evaluated strictly on standalone paragraphs from the deduplicated **UHAT** corpus (`3,592` paragraphs: `1,792` Human, `1,800` AI).\n"
            "- Single-sentence or very short snippets (`< 40` words) produce noisy stylometric statistics.\n"
            "- mBERT embeddings are capped at `256` subword tokens (matching thesis Sec. 3.7.2); longer paragraphs retain full TF-IDF and stylometric features.\n"
            "- **Strict Artifact-Free** mode removes punctuation and masks digits (`NUM`) before TF-IDF and mBERT, evaluating genuine stylistic and semantic cues without punctuation-spacing shortcuts."
        )

    analyze_btn.click(
        fn=predict_paragraph,
        inputs=[urdu_box, mode_radio, clf_radio],
        outputs=[result_md, diag_md, style_table],
    )
    clear_btn.click(
        fn=lambda: ("Enter an Urdu paragraph and click **Analyze Paragraph**.", "", pd.DataFrame(columns=["Stylometric Feature", "Value"])),
        inputs=None,
        outputs=[result_md, diag_md, style_table],
    )

if __name__ == "__main__":
    demo.launch()
