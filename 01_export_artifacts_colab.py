"""
One-run Google Colab export script for the Urdu AI-Generated Text Detector.

What this script does:
1. Loads the exact cleaned UHAT dataset (3,592 rows -> 2,873 train / 719 test, random_state=42).
2. Reuses your cached frozen mBERT embeddings (*.npy) from Google Drive if present
   (otherwise extracts them via google-bert/bert-base-multilingual-cased, max_length=256).
3. Fits and exports compact .joblib bundles for all 3 thesis conditions:
   - Normalized            (DAC Recommended Default — LR + Linear SVM C=1.0)
   - Strict_Artifact_Free  (Robustness Ablation     — LR + Linear SVM C=1.0)
   - Raw                   (Original Benchmark      — LR + Linear SVM C=0.5)
4. Prints held-out Macro-F1 scores so you can verify exact alignment with Table 4.16.
5. Saves artifacts/metadata.json and zips everything to:
   /content/drive/MyDrive/Final Thesis/Thesis/DEPLOY_ARTIFACTS/urdu_ai_detector_artifacts.zip

Usage in Google Colab:
- Upload features.py to the Colab working directory (or /content/drive/MyDrive/Final Thesis/Thesis/DEPLOY_ARTIFACTS/).
- Run: !python 01_export_artifacts_colab.py
"""

import gc
import json
import os
import shutil
import sys
import zipfile

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from transformers import AutoModel, AutoTokenizer

# Ensure local features.py is importable
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from features import (  # noqa: E402
    ALL_STYLE_COLS,
    STRICT_STYLE_COLS,
    extract_stylometric_features,
    normalize_urdu_text,
    strip_digits_and_punct,
)

# ---------------------------------------------------------------------------
# 1. Paths & Reproducibility (Exact Google Drive locations from Cell 113/114)
# ---------------------------------------------------------------------------
SEED = 42
MODEL_ID = "google-bert/bert-base-multilingual-cased"
MAX_LENGTH = 256
PCA_DIM = 256

BASE_DIR = "/content/drive/MyDrive/Final Thesis/Thesis"
DATASET_DIR = os.path.join(BASE_DIR, "Datasets")
DAC_DIR = os.path.join(BASE_DIR, "DAC_FINAL_SUBMISSION")
RAW_CACHE_DIR = os.path.join(DAC_DIR, "RAW_SVM_DL")

EXPORT_ROOT = os.path.join(BASE_DIR, "DEPLOY_ARTIFACTS")
ARTIFACTS_DIR = os.path.join(EXPORT_ROOT, "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

try:
    from google.colab import drive
    if not os.path.exists("/content/drive/MyDrive"):
        drive.mount("/content/drive")
except Exception:
    pass

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
print(f"Dataset dir: {DATASET_DIR}")
print(f"Export dir:  {ARTIFACTS_DIR}")

# ---------------------------------------------------------------------------
# 2. Load Exact Thesis Dataset (3,592 rows; 2,873 train / 719 test)
# ---------------------------------------------------------------------------
human_df = pd.read_csv(os.path.join(DATASET_DIR, "Human.csv"), encoding="utf-8-sig")[["Text", "Label"]].copy()
ai_df = pd.read_csv(os.path.join(DATASET_DIR, "AI.csv"), encoding="utf-8-sig")[["Text", "Label"]].copy()

human_df = human_df.dropna(subset=["Text"]).drop_duplicates(subset=["Text"]).copy()
ai_df = ai_df.dropna(subset=["Text"]).drop_duplicates(subset=["Text"]).copy()
human_df["Text"] = human_df["Text"].astype(str)
ai_df["Text"] = ai_df["Text"].astype(str)
human_df["Label"] = 0
ai_df["Label"] = 1

df = pd.concat([human_df, ai_df], ignore_index=True)
df["Text_Raw"] = df["Text"].str.strip()
df = df[df["Text_Raw"].str.len() > 0].reset_index(drop=True)
assert len(df) == 3592, f"Expected 3592 cleaned rows, got {len(df)}"

df["Text_Norm"] = df["Text_Raw"].apply(normalize_urdu_text)
df["Text_Strict"] = df["Text_Norm"].apply(strip_digits_and_punct)

y_all = df["Label"].to_numpy(dtype=np.int64)
train_idx, test_idx = train_test_split(
    np.arange(len(df)), test_size=0.20, random_state=SEED, stratify=y_all
)
y_train, y_test = y_all[train_idx], y_all[test_idx]

overlap = len(set(df.iloc[train_idx]["Text_Norm"]) & set(df.iloc[test_idx]["Text_Norm"]))
print(f"Split: Train={len(y_train)} | Test={len(y_test)} | Post-norm overlap={overlap}")

# Exact 63-word stopword stylometric features (Table 3.4 / Cell 113)
style_raw_df = pd.DataFrame([extract_stylometric_features(t) for t in df["Text_Raw"]])
style_norm_df = pd.DataFrame([extract_stylometric_features(t) for t in df["Text_Norm"]])

X_style_raw = style_raw_df[ALL_STYLE_COLS].to_numpy(dtype=np.float32)
X_style_norm = style_norm_df[ALL_STYLE_COLS].to_numpy(dtype=np.float32)
X_style_strict = style_norm_df[STRICT_STYLE_COLS].to_numpy(dtype=np.float32)


# ---------------------------------------------------------------------------
# 3. Cached mBERT Embedding Loader (extracts only if cache is missing)
# ---------------------------------------------------------------------------
@torch.no_grad()
def load_or_extract_mbert(text_list, cache_path, batch_size=16):
    if os.path.exists(cache_path):
        arr = np.load(cache_path).astype(np.float32)
        if arr.shape[0] == len(text_list):
            print(f"  Loaded cached mBERT: {cache_path} {arr.shape}")
            return arr
        print(f"  WARNING: Cache size mismatch ({arr.shape[0]} vs {len(text_list)}), re-extracting...")

    print(f"  Extracting mBERT embeddings -> {cache_path} (n={len(text_list)})...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    mod = AutoModel.from_pretrained(MODEL_ID).to(DEVICE)
    mod.eval()
    chunks = []
    for i in range(0, len(text_list), batch_size):
        batch = text_list[i:i + batch_size]
        enc = tok(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(DEVICE)
        out = mod(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = ((out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)).cpu().numpy().astype(np.float32)
        chunks.append(pooled)
    arr = np.vstack(chunks)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.save(cache_path, arr)
    del mod, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  Saved {cache_path} {arr.shape}")
    return arr


def make_linear_svc(c_value: float) -> LinearSVC:
    try:
        return LinearSVC(C=c_value, dual="auto", max_iter=5000, random_state=SEED)
    except TypeError:
        return LinearSVC(C=c_value, dual=False, max_iter=5000, random_state=SEED)


# ---------------------------------------------------------------------------
# 4. Fit & Export All 3 Conditions (LR + Linear SVM)
# ---------------------------------------------------------------------------
CONFIGS = [
    {
        "name": "Normalized",
        "label": "Normalized (Recommended — DAC)",
        "text_col": "Text_Norm",
        "S_all": X_style_norm,
        "style_cols": ALL_STYLE_COLS,
        "svm_c": 1.0,
        "tr_cache": os.path.join(DAC_DIR, "mbert_tr_Normalized.npy"),
        "te_cache": os.path.join(DAC_DIR, "mbert_te_Normalized.npy"),
        "expected": {"lr_f1": 0.9082, "svm_f1": 0.9082},
    },
    {
        "name": "Strict_Artifact_Free",
        "label": "Strict Artifact-Free (Robustness Ablation)",
        "text_col": "Text_Strict",
        "S_all": X_style_strict,
        "style_cols": STRICT_STYLE_COLS,
        "svm_c": 1.0,
        "tr_cache": os.path.join(DAC_DIR, "mbert_tr_Strict_Artifact_Free.npy"),
        "te_cache": os.path.join(DAC_DIR, "mbert_te_Strict_Artifact_Free.npy"),
        "expected": {"lr_f1": 0.8665, "svm_f1": 0.8706},
    },
    {
        "name": "Raw",
        "label": "Original (Raw Benchmark)",
        "text_col": "Text_Raw",
        "S_all": X_style_raw,
        "style_cols": ALL_STYLE_COLS,
        "svm_c": 0.5,
        "tr_cache": os.path.join(RAW_CACHE_DIR, "mbert_tr_Raw.npy"),
        "te_cache": os.path.join(RAW_CACHE_DIR, "mbert_te_Raw.npy"),
        "expected": {"lr_f1": 0.9249, "svm_f1": 0.9263},
    },
]

summary = {
    "thesis_title": "Combining Deep Contextual Embeddings and Stylometric Features for Interpretable AI-Generated Urdu Text Detection",
    "author": "Noor Ali (CIIT/SP24-RCS-006/ISB)",
    "embedding_model": MODEL_ID,
    "max_length": MAX_LENGTH,
    "pca_dim": PCA_DIM,
    "stopword_count": 63,
    "seed": SEED,
    "n_train": int(len(y_train)),
    "n_test": int(len(y_test)),
    "conditions": {},
}

for cfg in CONFIGS:
    name = cfg["name"]
    print(f"\n=== Exporting condition: {name} ===")
    txt_tr = df.iloc[train_idx][cfg["text_col"]].tolist()
    txt_te = df.iloc[test_idx][cfg["text_col"]].tolist()

    E_tr = load_or_extract_mbert(txt_tr, cfg["tr_cache"])
    E_te = load_or_extract_mbert(txt_te, cfg["te_cache"])

    scaler = StandardScaler()
    S_tr_s = scaler.fit_transform(cfg["S_all"][train_idx]).astype(np.float32)
    S_te_s = scaler.transform(cfg["S_all"][test_idx]).astype(np.float32)

    pca = PCA(n_components=PCA_DIM, random_state=SEED)
    E_tr_p = pca.fit_transform(E_tr).astype(np.float32)
    E_te_p = pca.transform(E_te).astype(np.float32)
    pca_var = round(float(pca.explained_variance_ratio_.sum() * 100.0), 2)

    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
        lowercase=False,
        dtype=np.float32,
    )
    char_vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        max_features=10000,
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
        lowercase=False,
        dtype=np.float32,
    )
    W_tr = word_vec.fit_transform(txt_tr)
    W_te = word_vec.transform(txt_te)
    C_tr = char_vec.fit_transform(txt_tr)
    C_te = char_vec.transform(txt_te)

    H_tr = hstack([csr_matrix(S_tr_s), csr_matrix(E_tr_p), W_tr, C_tr]).tocsr()
    H_te = hstack([csr_matrix(S_te_s), csr_matrix(E_te_p), W_te, C_te]).tocsr()

    # Primary Classifier: Logistic Regression (Table 3.8)
    lr = LogisticRegression(
        C=1.0, penalty="l2", solver="lbfgs", max_iter=2000, random_state=SEED
    )
    lr.fit(H_tr, y_train)
    lr_pred = lr.predict(H_te)
    lr_f1 = round(float(f1_score(y_test, lr_pred, average="macro")), 4)
    lr_acc = round(float(accuracy_score(y_test, lr_pred)), 4)
    lr_cm = [int(x) for x in confusion_matrix(y_test, lr_pred).ravel()]

    # Margin-based Linear SVM (Sec. 3.9.1)
    svm = make_linear_svc(cfg["svm_c"])
    svm.fit(H_tr, y_train)
    svm_pred = svm.predict(H_te)
    svm_f1 = round(float(f1_score(y_test, svm_pred, average="macro")), 4)
    svm_acc = round(float(accuracy_score(y_test, svm_pred)), 4)
    svm_cm = [int(x) for x in confusion_matrix(y_test, svm_pred).ravel()]

    print(
        f"  Hybrid dims: {H_tr.shape[1]} | PCA var: {pca_var}%\n"
        f"  LR  Macro-F1: {lr_f1:.4f} (expected ~{cfg['expected']['lr_f1']:.4f}) | Acc={lr_acc:.4f} | CM={lr_cm}\n"
        f"  SVM Macro-F1: {svm_f1:.4f} (expected ~{cfg['expected']['svm_f1']:.4f}) | Acc={svm_acc:.4f} | CM={svm_cm} | C={cfg['svm_c']}"
    )

    bundle = {
        "condition": name,
        "label": cfg["label"],
        "style_cols": cfg["style_cols"],
        "scaler": scaler,
        "pca": pca,
        "word_vec": word_vec,
        "char_vec": char_vec,
        "lr": lr,
        "svm": svm,
        "svm_c": cfg["svm_c"],
        "pca_var": pca_var,
        "hybrid_dims": int(H_tr.shape[1]),
        "metrics": {
            "lr_macro_f1": lr_f1,
            "lr_accuracy": lr_acc,
            "lr_cm_tn_fp_fn_tp": lr_cm,
            "svm_macro_f1": svm_f1,
            "svm_accuracy": svm_acc,
            "svm_cm_tn_fp_fn_tp": svm_cm,
        },
    }
    out_path = os.path.join(ARTIFACTS_DIR, f"{name}.joblib")
    joblib.dump(bundle, out_path, compress=3)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"  Saved {out_path} ({size_mb:.2f} MB)")

    summary["conditions"][name] = {
        "label": cfg["label"],
        "file": f"{name}.joblib",
        "size_mb": round(size_mb, 2),
        "style_count": len(cfg["style_cols"]),
        "hybrid_dims": int(H_tr.shape[1]),
        "pca_var_pct": pca_var,
        "svm_c": cfg["svm_c"],
        "metrics": bundle["metrics"],
    }

meta_path = os.path.join(ARTIFACTS_DIR, "metadata.json")
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

# Zip artifacts/ folder for easy download and HF Spaces / GitHub upload
zip_path = os.path.join(EXPORT_ROOT, "urdu_ai_detector_artifacts.zip")
if os.path.exists(zip_path):
    os.remove(zip_path)
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(ARTIFACTS_DIR):
        for fn in files:
            full = os.path.join(root, fn)
            arc = os.path.relpath(full, EXPORT_ROOT)
            zf.write(full, arc)

zip_mb = os.path.getsize(zip_path) / (1024 * 1024)
print(f"\nDONE! Artifacts zipped to: {zip_path} ({zip_mb:.2f} MB)")
print("Upload the 'artifacts/' folder alongside app.py, features.py, requirements.txt, and README.md to Hugging Face Spaces.")
