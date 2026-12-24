**Live Interactive Detector:** https://urdu-ai-text-detector-evaxs2fhaxaez6gpucwza3.streamlit.app/
---

title: AI-Generated Urdu Text Detector
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.12.0
app_file: app.py
pinned: false
license: mit
---

# AI-Generated Urdu Text Detector

Interactive detector and clean reproducibility repository for the MS Computer Science thesis:

> **Combining Deep Contextual Embeddings and Stylometric Features for Interpretable AI-Generated Urdu Text Detection**  
> **Noor Ali** (`CIIT/SP24-RCS-006/ISB`), Department of Computer Science, COMSATS University Islamabad (Fall 2026)  
> **Supervisor:** Dr. Zobia Rehman &nbsp;|&nbsp; **Co-Supervisor:** Mr. Tanveer Ahmed

## Architecture Overview

Each standalone Urdu paragraph is converted into a sparse–dense hybrid feature vector (up to **15,276** dimensions in `Normalized`/`Raw`; **15,270** in `Strict Artifact-Free`):

1. **Stylometric Features (`20` / `14` in Strict):** Mutual Information–selected features extracted via script-aware regex tokenization and the curated **63-word Urdu stopword list** (`Table 3.4`), scaled with `StandardScaler` fit strictly on the training split.
2. **Contextual Embeddings (`768 → 256`):** Frozen `google-bert/bert-base-multilingual-cased` (mBERT) with attention-mask mean pooling (`max_length = 256`), reduced via training-only `PCA(256, random_state=42)`.
3. **Word-Level TF-IDF (`≤ 5,000`):** Unigrams & bigrams `(1, 2)`, `sublinear_tf=True`, `min_df=2`, `max_df=0.95`, `lowercase=False`.
4. **Character-Level TF-IDF (`≤ 10,000`):** Character n-grams `(2, 5)`, `sublinear_tf=True`, `min_df=2`, `max_df=0.95`, `lowercase=False`.

## Verified Held-Out Test Results (`n = 719`, Stratified 80:20, `random_state = 42`)

| Condition | Model | Macro-F1 | Accuracy | `(TN, FP, FN, TP)` |
| :--- | :--- | :---: | :---: | :---: |
| **Original (Raw)** | Hybrid LR *(Primary)* | `0.9207` | `0.9207` | `(333, 26, 31, 329)` |
| **Original (Raw)** | Linear SVM (`C = 0.5`) | `0.9263` | `0.9263` | `(332, 27, 26, 334)` |
| **Original (Raw)** | XGBoost | `0.9235` | `0.9235` | `(334, 25, 30, 330)` |
| **Original (Raw)** | Hard Majority Vote | `0.9249` | `0.9249` | `(337, 22, 32, 328)` |
| **Original (Raw)** | GMFN (DL Fusion) | `0.8942` | `0.8943` | `(330, 29, 47, 313)` |
| **Original (Raw)** | Random Forest | `0.8705` | `0.8707` | `(327, 32, 61, 299)` |
| **Original (Raw)** | BiLSTM + Attention (DL) | `0.8172` | `0.8178` | `(315, 44, 87, 273)` |
| **Normalized (DAC — Default)** | Hybrid LR *(Primary)* | **`0.9082`** | `0.9082` | `(324, 35, 31, 329)` |
| **Normalized (DAC — Default)** | Linear SVM (`C = 1.0`) | **`0.9082`** | `0.9082` | `(326, 33, 33, 327)` |
| **Normalized (DAC — Default)** | XGBoost | `0.9068` | `0.9068` | `(329, 30, 37, 323)` |
| **Normalized (DAC — Default)** | Hard Majority Vote | `0.8998` | `0.8999` | `(328, 31, 41, 319)` |
| **Normalized (DAC — Default)** | GMFN (DL Fusion) | `0.8720` | `0.8720` | `(316, 43, 49, 311)` |
| **Normalized (DAC — Default)** | Random Forest | `0.8233` | `0.8234` | `(305, 54, 73, 287)` |
| **Normalized (DAC — Default)** | BiLSTM + Attention (DL) | `0.7704` | `0.7705` | `(270, 89, 76, 284)` |
| **Strict Artifact-Free** | Hybrid LR *(Primary)* | `0.8665` | `0.8665` | `(315, 44, 52, 308)` |
| **Strict Artifact-Free** | Linear SVM (`C = 1.0`) | **`0.8706`** | `0.8707` | `(317, 42, 51, 309)` |
| **Strict Artifact-Free** | GMFN (DL Fusion) | `0.8398` | `0.8401` | `(315, 44, 71, 289)` |
| **Strict Artifact-Free** | XGBoost | `0.8316` | `0.8317` | `(307, 52, 69, 291)` |
| **Strict Artifact-Free** | Hard Majority Vote | `0.8316` | `0.8317` | `(308, 51, 70, 290)` |
| **Strict Artifact-Free** | BiLSTM + Attention (DL) | `0.7756` | `0.7761` | `(262, 97, 64, 296)` |
| **Strict Artifact-Free** | Random Forest | `0.7614` | `0.7622` | `(294, 65, 106, 254)` |

Single-representation baselines (`LR`): `Normalized` — mBERT `0.8887`, TF-IDF `0.8495`, Stylometry `0.7885` | `Strict Artifact-Free` — mBERT `0.8202`, TF-IDF `0.8059`, Stylometry `0.7690`.

## Repository Contents

- `app.py` — Gradio RTL Urdu web interface (CPU-friendly for Hugging Face Spaces free tier).
- `features.py` — Shared exact preprocessing, 63-word Urdu stopwords, and stylometric feature extraction.
- `01_export_artifacts_colab.py` — One-run Google Colab script to generate compact `.joblib` artifacts (`Normalized`, `Strict_Artifact_Free`, `Raw`).
- `Noor_Ali_Thesis_Final_Clean_Code.ipynb` — Clean, thesis-only reproducible notebook (old/deprecated experiments removed).
- `requirements.txt` — Python dependencies.

## Quick Setup

1. Run `01_export_artifacts_colab.py` once in Google Colab (with `features.py` in the same directory) to generate `artifacts/` (`Normalized.joblib`, `Strict_Artifact_Free.joblib`, `Raw.joblib`, `metadata.json`).
2. Run locally:
   ```bash
   pip install -r requirements.txt
   python app.py
   ```
3. Or upload `app.py`, `features.py`, `requirements.txt`, `README.md`, and the `artifacts/` folder to a free **Hugging Face Spaces (Gradio, CPU Basic)** repository.

## Note on Limitations & Datasets

- The raw UHAT dataset CSV files are **not** bundled here; users reproducing training should obtain UHAT from the original authors (Ammar et al., 2025).
- Performance is evaluated at the **paragraph level** (~165–198 words average); very short inputs (`< 40` words) reduce stylometric reliability.
- mBERT sequences longer than `256` subword tokens are truncated (consistent with thesis Sec. 3.7.2).
