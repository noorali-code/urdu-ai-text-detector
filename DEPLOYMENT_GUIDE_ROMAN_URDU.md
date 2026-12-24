# Deployment Guide (Roman Urdu) — Colab → Hugging Face Spaces → GitHub

Ye short 4-step guide follow karke aap **bilkul free** apna MS Thesis Urdu AI Detector live host kar sakti hain aur Sir ko working link bhej sakti hain.

---

## Step 1: Google Colab mein `.joblib` model files export karein (~15–30 seconds)
1. Google Colab kholein (Drive mount hone dein jahan aapka `Final Thesis/Thesis/` folder hai).
2. Left panel (**Files**) mein ye 2 files upload karein:
   - `features.py`
   - `01_export_artifacts_colab.py`
3. Ek Colab cell mein run karein:
   ```python
   !python 01_export_artifacts_colab.py
   ```
4. Script aapke cached `mbert_*.npy` files automatically load kar legi, Macro-F1 print karegi (verify karein: Normalized LR/SVM `~0.9082`, Strict `~0.8665 / 0.8706`), aur chhota zip bana degi:
   `MyDrive/Final Thesis/Thesis/DEPLOY_ARTIFACTS/urdu_ai_detector_artifacts.zip`
5. Is zip ko download karke extract karein → aapko `artifacts/` folder milega (`Normalized.joblib`, `Strict_Artifact_Free.joblib`, `Raw.joblib`, `metadata.json`).

---

## Step 2: Hugging Face Spaces par Live Demo Upload karein (FREE CPU Basic)
1. [huggingface.co/spaces](https://huggingface.co/spaces) par free account banayein → **Create new Space**.
2. Settings:
   - **Space name:** `urdu-ai-text-detector`
   - **SDK:** `Gradio`
   - **Hardware:** `CPU basic (Free)`
   - **Visibility:** `Public`
3. **Files → Add file → Upload files** mein ye sab upload kar dein:
   - `app.py`
   - `features.py`
   - `requirements.txt`
   - `README.md`
   - `artifacts/` folder (jis mein 3 `.joblib` files + `metadata.json` hain)
4. 2–3 minute wait karein jab tak status **Running** na ho jaye!

---

## Step 3: GitHub Repository Upload karein (Reproducibility ke liye)
1. [github.com/new](https://github.com/new) par repo banayein: `urdu-ai-text-detector` (`Public`).
2. Ye files upload karein (raw CSV datasets aur `.npy` files **mat** upload karein — `.gitignore` unhein block rakhta hai):
   - `app.py`, `features.py`, `01_export_artifacts_colab.py`
   - `Noor_Ali_Thesis_Final_Clean_Code.ipynb`
   - `requirements.txt`, `README.md`, `.gitignore`
3. GitHub `README.md` ke top par apna Hugging Face live demo link add kar dein.

---

## Step 4: Sir ko Reply Template
> Assalam-o-Alaikum Sir,  
> Mere MS thesis (*Combining Deep Contextual Embeddings and Stylometric Features for Interpretable AI-Generated Urdu Text Detection*) ka live interactive detector aur cleaned reproducibility code upload ho chuka hai:  
> - **Live Detector (Hugging Face Spaces):** `<APNA_HF_SPACE_LINK>`  
> - **Clean Thesis Code (GitHub):** `<APNA_GITHUB_REPO_LINK>`  
>  
> Detector mein default **Normalized (DAC)** mode selected hai (Hybrid LR & Linear SVM, Macro-F1 = **0.9082**), aur **Strict Artifact-Free** aur **Original (Raw)** modes bhi switch kiye ja sakte hain. Behtar accuracy ke liye poora Urdu paragraph (40+ words) paste kijiye ga.
