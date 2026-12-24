"""
Streamlit Community Cloud (FREE Tier) Web App for AI-Generated Urdu Text Detection.

Thesis: "Combining Deep Contextual Embeddings and Stylometric Features for
Interpretable AI-Generated Urdu Text Detection"
Author: Noor Ali (CIIT/SP24-RCS-006/ISB), COMSATS University Islamabad
Supervisor: Dr. Zobia Rehman | Co-Supervisor: Mr. Tanveer Ahmed
"""

import os
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from scipy.sparse import csr_matrix, hstack
from transformers import AutoModel, AutoTokenizer

from features import preprocess_for_condition

# ---------------------------------------------------------------------------
# 1. Page Config & RTL Urdu Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI-Generated Urdu Text Detector — Noor Ali (MS Thesis)",
    page_icon="🔍",
    layout="wide",
)

st.markdown(
    """
    <style>
    textarea[aria-label="Urdu Paragraph Input (اردو پیراگراف درج کریں)"] {
        direction: rtl !important;
        text-align: right !important;
        font-family: "Noto Nastaliq Urdu", "Jameel Noori Nastaleeq", "Segoe UI", Tahoma, sans-serif !important;
        font-size: 1.08rem !important;
        line-height: 2.0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(APP_DIR, "artifacts")
MODEL_ID = "google-bert/bert-base-multilingual-cased"
MAX_LENGTH = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODE_OPTIONS = {
    "Normalized (Recommended — DAC)": "Normalized",
    "Strict Artifact-Free (No Punctuation / Masked Digits)": "Strict_Artifact_Free",
    "Original (Raw Benchmark)": "Raw",
}

DEMO_EXAMPLES = {
    "Human-Written Excerpt (Thesis Table 3.1, p. 22)": (
        "اسلامی حکومت اگر چہ کہنے کو اورنگ زیب عالمگیر کی وفات (۱۷۰۷ء) کے انیسویں قائم رہی "
        "لیکن در اصل حکومت اور امرا دونوں کی طاقت اور سطوت اٹھارہویں صدی کے وسط تک ختم ہو چکی تھی۔"
    ),
    "AI-Generated Excerpt (Thesis Table 3.1, p. 22)": (
        "اورنگ زیب کی موت (1707ء) کے بعد، بھلے ہی مسلمانوں کی حکومت قائم رہی، "
        "لیکن اٹھارویں صدی کے وسط تک حکومت اور امیر دونوں کی طاقت کمزور ہو گئی تھی۔"
    ),
}

# Limit CPU thread overhead on constrained free containers
if DEVICE.type == "cpu":
    torch.set_num_threads(2)


@st.cache_resource(show_spinner="Loading pretrained mBERT backbone (one-time startup)...")
def load_mbert():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID, low_cpu_mem_usage=True).to(DEVICE)
    model.eval()
    return tokenizer, model


@st.cache_resource(show_spinner=False)
def load_bundle(condition: str):
    path = os.path.join(ARTIFACTS_DIR, f"{condition}.joblib")
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def available_conditions() -> Dict[str, str]:
    found = {}
    for label, key in MODE_OPTIONS.items():
        if os.path.exists(os.path.join(ARTIFACTS_DIR, f"{key}.joblib")):
            found[label] = key
    return found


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


# ---------------------------------------------------------------------------
# 2. Header & Status
# ---------------------------------------------------------------------------
st.title("AI-Generated Urdu Text Detector")
st.markdown(
    "**Combining Deep Contextual Embeddings (mBERT + PCA) and Stylometric Features with Word/Character TF-IDF**  \n"
    "*MS Computer Science Thesis — Noor Ali (`CIIT/SP24-RCS-006/ISB`), COMSATS University Islamabad*  \n"
    "*Supervisor: Dr. Zobia Rehman &nbsp;|&nbsp; Co-Supervisor: Mr. Tanveer Ahmed*"
)

found = available_conditions()
if found:
    st.caption(
        f"Loaded conditions: {', '.join(f'`{v}`' for v in found.values())} "
        f"| Device: `{DEVICE}` | Backbone: `{MODEL_ID}`"
    )
else:
    st.error(
        "No `.joblib` model files found in `artifacts/`. Please upload `artifacts/Normalized.joblib`, "
        "`artifacts/Strict_Artifact_Free.joblib`, and `artifacts/Raw.joblib` to your GitHub repository."
    )

# ---------------------------------------------------------------------------
# 3. Main Interface
# ---------------------------------------------------------------------------
if "urdu_text" not in st.session_state:
    st.session_state["urdu_text"] = ""

col_left, col_right = st.columns([3, 2], gap="large")

with col_left:
    ex_cols = st.columns(len(DEMO_EXAMPLES))
    for i, (ex_label, ex_text) in enumerate(DEMO_EXAMPLES.items()):
        if ex_cols[i].button(f"Load: {ex_label}", use_container_width=True):
            st.session_state["urdu_text"] = ex_text

    raw_text = st.text_area(
        "Urdu Paragraph Input (اردو پیراگراف درج کریں)",
        key="urdu_text",
        height=210,
        placeholder="یہاں مکمل اردو پیراگراف پیسٹ کریں (بہتر نتائج کے لیے 40 سے زیادہ الفاظ)...",
    )

    opt1, opt2 = st.columns(2)
    mode_label = opt1.selectbox("Preprocessing Mode", list(MODE_OPTIONS.keys()), index=0)
    clf_name = opt2.selectbox("Classifier", ["Logistic Regression (Primary)", "Linear SVM"], index=0)

    analyze_clicked = st.button("Analyze Paragraph", type="primary", use_container_width=True)

with col_right:
    st.subheader("Prediction Result")
    result_container = st.container()

if analyze_clicked:
    condition = MODE_OPTIONS[mode_label]
    if not raw_text or not raw_text.strip():
        result_container.warning("Please enter an Urdu paragraph to analyze.")
    else:
        bundle = load_bundle(condition)
        if bundle is None:
            result_container.error(f"Missing model artifact: `artifacts/{condition}.joblib`.")
        else:
            with st.spinner("Analyzing paragraph (preprocessing + mBERT + hybrid classifier)..."):
                model_text, style_vec, style_dict, word_count = preprocess_for_condition(raw_text, condition)
                if not model_text.strip():
                    result_container.warning("Input became empty after preprocessing. Please enter valid Urdu text.")
                else:
                    emb_raw, raw_tokens, was_truncated = extract_mbert_embedding(model_text)
                    s_scaled = bundle["scaler"].transform(style_vec).astype(np.float32)
                    e_pca = bundle["pca"].transform(emb_raw).astype(np.float32)
                    w_tf = bundle["word_vec"].transform([model_text])
                    c_tf = bundle["char_vec"].transform([model_text])
                    H = hstack([csr_matrix(s_scaled), csr_matrix(e_pca), w_tf, c_tf]).tocsr()

                    with result_container:
                        if clf_name.startswith("Logistic Regression"):
                            clf = bundle["lr"]
                            pred = int(clf.predict(H)[0])
                            probs = clf.predict_proba(H)[0]
                            p_human, p_ai = float(probs[0]), float(probs[1])
                            if pred == 1:
                                st.error("### Prediction: **AI-Generated (Label 1)**")
                            else:
                                st.success("### Prediction: **Human-Written (Label 0)**")
                            m1, m2 = st.columns(2)
                            m1.metric("Human-Written Probability", f"{p_human * 100:.2f}%")
                            m2.metric("AI-Generated Probability", f"{p_ai * 100:.2f}%")
                            st.caption(
                                f"Hybrid Logistic Regression (`C=1.0`, `lbfgs`) | `{condition}` | "
                                f"`{bundle['hybrid_dims']:,}` hybrid features | PCA variance `{bundle['pca_var']:.2f}%`"
                            )
                        else:
                            clf = bundle["svm"]
                            pred = int(clf.predict(H)[0])
                            margin = float(clf.decision_function(H)[0])
                            if pred == 1:
                                st.error("### Prediction: **AI-Generated (Label 1)**")
                            else:
                                st.success("### Prediction: **Human-Written (Label 0)**")
                            st.metric("Linear SVM Decision Score", f"{margin:+.4f}")
                            st.caption(
                                f"Positive → AI-Generated, Negative → Human-Written | "
                                f"Linear SVM (`C={bundle['svm_c']}`, margin-based — not a calibrated probability) | "
                                f"`{condition}` ({bundle['hybrid_dims']:,} features)"
                            )

                        st.info(
                            f"**Lexical Words:** `{word_count}` &nbsp;|&nbsp; "
                            f"**mBERT Subword Tokens:** `{raw_tokens}` *(max `{MAX_LENGTH}`)*"
                        )
                        if word_count < 40:
                            st.warning(
                                "**Short-Text Warning:** Fewer than 40 words detected. "
                                "Trained on UHAT paragraphs averaging **~165–198 words**; stylometric ratios "
                                "are less reliable on short snippets."
                            )
                        if was_truncated:
                            st.warning(
                                f"**Truncation Notice:** Exceeded `{MAX_LENGTH}` mBERT tokens — "
                                f"truncated to the first `{MAX_LENGTH}` tokens (matching thesis Sec. 3.7.2)."
                            )

                    with st.expander("Extracted Stylometric Features (Exact Thesis Features)", expanded=True):
                        df_style = pd.DataFrame(
                            [{"Stylometric Feature": k, "Value": round(float(v), 6)} for k, v in style_dict.items()]
                        )
                        st.dataframe(df_style, use_container_width=True, hide_index=True)

with st.expander("Verified Held-Out Test Results & Scope Notes (n = 719)", expanded=False):
    st.markdown(
        """
| Condition | Classifier | Macro-F1 | Accuracy | `(TN, FP, FN, TP)` |
| :--- | :--- | :---: | :---: | :---: |
| **Normalized (Recommended — DAC)** | Logistic Regression *(Primary)* | **0.9082** | 0.9082 | `(324, 35, 31, 329)` |
| **Normalized (Recommended — DAC)** | Linear SVM (`C = 1.0`) | **0.9082** | 0.9082 | `(326, 33, 33, 327)` |
| **Strict Artifact-Free** | Logistic Regression *(Primary)* | **0.8665** | 0.8665 | `(315, 44, 52, 308)` |
| **Strict Artifact-Free** | Linear SVM (`C = 1.0`) | **0.8706** | 0.8707 | `(317, 42, 51, 309)` |
| **Original (Raw)** | Logistic Regression *(Primary)* | **0.9207** | 0.9207 | `(333, 26, 31, 329)` |
| **Original (Raw)** | Linear SVM (`C = 0.5`) | **0.9263** | 0.9263 | `(332, 27, 26, 334)` |

- Trained strictly on standalone deduplicated **UHAT** paragraphs (`3,592` total: `1,792` Human, `1,800` AI; `80:20` stratified split, `random_state = 42`).
- Uses the exact **63-word curated Urdu stopword list** (`Table 3.4` / `Cell 80` / `Cell 113`).
- `Strict Artifact-Free` removes punctuation and masks digits (`NUM`) before TF-IDF and mBERT.
        """
    )
