# AI Skincare Routine Assistant

> **Machine Learning Course Group Project (4 Students) — Spring 2026**

An end-to-end computer vision and recommendation web application that analyzes facial skin photos to detect common skin concerns, builds a personalized skincare routine matched to user preferences, ranks skincare products via TF-IDF + Cosine KNN ingredient similarity, and provides interactive guidance through an AI skincare assistant (**Dr. Glow**).

---

## Highlights

- **Curated Multi-Source Skin Image Dataset:** Combined multiple public skin-condition datasets and manually filtered/selected clean, relevant images (discarding noisy, duplicate, or mislabeled samples) to assemble a balanced 6-class dataset normalized for lighting variations.
- **85.83% Test Accuracy (0.86 Macro F1):** Extracted deep visual embeddings using pretrained **MobileNetV2** and trained a **Soft-Voting Ensemble** (RBF **SVM** + **Random Forest**).
- **Iterative ML Experimentation:** Benchmarked raw-pixel Linear SVM, PCA dimensionality reduction, HOG features with horizontal-flip augmentation & multi-label One-vs-Rest classification, and CNN transfer-learning feature extraction.
- **6-Step Interactive Streamlit App:** Supports multi-angle photo upload or live webcam capture, user validation, budget/origin/ingredient filtering (Korean, Egyptian, International, fragrance-free, pregnancy-safe), routine generation, and a Groq-powered AI dermatologist chat.

---

## Dataset Construction

### 1. Curated Multi-Source Skin Image Dataset
A major focus of this project was assembling a clean, well-balanced facial skin dataset by combining multiple public sources and selectively filtering images rather than training blindly on a single noisy dump:

- **Combining & Selective Curation:** Merged multiple public skin-condition datasets (including Kaggle's *Skin Issues v2* — 9,769 images across 5 classes — alongside Roboflow acne, pigmentation, aging, and clear-skin subsets). Images were reviewed so only clear, representative samples were selected while noisy, blurry, or mislabeled images were excluded.
- **Class Balancing:** Balanced the final curated dataset (`selected_skin_dataset_balanced`) to **1,799 images (~300 images per class)** across **6 target classes**:

| Class | Images | Train (80%) | Test (20%) |
| --- | :---: | :---: | :---: |
| `acne` | 300 | 240 | 60 |
| `blackheads` | 300 | 240 | 60 |
| `clear skin` | 300 | 240 | 60 |
| `dark spots` | 300 | 240 | 60 |
| `whiteheads` | 299 | 239 | 60 |
| `wrinkles` | 300 | 240 | 60 |
| **Total** | **1,799** | **1,439** | **360** |

- **Cross-Dataset Lighting Normalization:** Because combined public datasets vary widely in lighting, contrast, and color balance, every image passes through resizing (`224×224`) and **YUV luminance histogram equalization** (`cv2.equalizeHist` on the Y channel) before MobileNetV2 feature extraction.
- **External Multi-Angle Evaluation:** Also tested model generalization on a separate multi-angle facial skin dataset (`15` subjects with front, left-side, and right-side images; see `experiments/test_new_model.py`).

> **Repository Size & Licensing Note:** Raw image datasets and large serialized `.pkl`/`.zip` archives are excluded from this GitHub repository (via `.gitignore`) to stay within GitHub's 100 MB file-size limit and respect third-party dataset redistribution terms. All training notebooks, evaluation outputs, confusion matrices, and the curated dermatological ingredient knowledge base are included.

### 2. Skincare Product & Ingredient Datasets
- **Dermatological Knowledge Base (`data/ingredients.csv`):** Curated condition-to-ingredient mappings with causes, recommended active ingredients, care tips, and medical references (WebMD, Cleveland Clinic, DermNet NZ, Mayo Clinic, Medscape).
- **Product Catalog (Local CSVs):** Integrates multi-origin skincare catalogs (Korean cosmetics, SkinSort, SkinSAFE, and clean skincare datasets) for ingredient-based product matching.

---

## Model Progression & Evaluation

| Iteration | Features & Preprocessing | Classifier | Dataset | Test Result |
| --- | --- | --- | --- | --- |
| 1. Baseline | Raw RGB pixels (`64×64`, flattened) | Linear SVM | 5-class Skin v2 (9,769 imgs) | 80.3% Accuracy |
| 2. Dimensionality Reduction | Raw pixels + PCA (150 components) | LinearSVC + Decision Tree Voting | 5-class Skin v2 | Faster classical baseline |
| 3. Texture + Augmentation | YUV equalization + HOG (`128×128`) + horizontal flip (19,538 samples) | One-vs-Rest Multi-Label Linear SVM | 5-class Skin v2 | 81.2% Accuracy / 0.76 Macro F1 |
| **4. Final Model** | **YUV equalization + MobileNetV2 (`224×224`, 1,280-D embeddings)** | **Soft-Voting Ensemble (RBF SVM `C=10` + 400-tree Random Forest)** | **6-class Curated Multi-Source Dataset (1,799 imgs)** | **85.83% Accuracy / 0.86 Macro F1** |

### Final Model Per-Class Performance (360 Held-Out Test Images)

| Condition | Precision | Recall | F1-Score | Support |
| --- | :---: | :---: | :---: | :---: |
| `acne` | 0.75 | 0.70 | 0.72 | 60 |
| `blackheads` | 0.79 | 0.82 | 0.80 | 60 |
| `clear skin` | 0.94 | 0.97 | 0.95 | 60 |
| `dark spots` | 0.85 | 0.77 | 0.81 | 60 |
| `whiteheads` | 0.97 | 0.97 | 0.97 | 60 |
| `wrinkles` | 0.85 | 0.93 | 0.89 | 60 |
| **Overall Accuracy / Macro Avg** | **0.86** | **0.86** | **0.86** | **360** |

---

## System Architecture

```mermaid
flowchart LR
    A["Multi-Angle Photos<br/>(Upload or Camera)"] --> B["Preprocess<br/>224x224 + YUV Hist Eq"]
    B --> C["MobileNetV2<br/>1280-D Embeddings"]
    C --> D["Soft-Voting Ensemble<br/>RBF SVM + Random Forest"]
    D --> E["User Validation<br/>& Preferences"]
    E --> F["TF-IDF + Cosine KNN<br/>Product Recommender"]
    F --> G["Personalized Routine<br/>+ Dr. Glow AI Chat"]
```

### 6-Step Streamlit Workflow (`app/app.py`)
1. **Upload Photos:** Upload multiple angles or capture photos directly from a webcam.
2. **AI Skin Analysis:** Aggregates probabilities across uploaded angles (`combine_predictions`) to highlight top skin concerns.
3. **Validation:** Allows the user to review and confirm or adjust detected concerns.
4. **Preferences:** Filter by skin type, product origin (`Any`, `Korean`, `Egyptian`, `International`), budget range, routine complexity (`Simple`, `Standard`, `Advanced`), ingredient style (`Natural-focused`, `Active/clinical-focused`), fragrance-free, pregnancy-safe, and avoided/preferred ingredients.
5. **Personalized Routine + Dr. Glow:** Recommends a step-by-step routine (Cleanser, Toner/Exfoliant, Treatment/Serum, Moisturizer, Sunscreen) and embeds an interactive AI Dermatologist chatbot powered by Groq (`llama-3.1-8b-instant`).
6. **Top Matching Products:** Displays the top 30 ranked skincare products with matched ingredients, KNN similarity, and composite scores.

---

## Repository Structure

```text
Skincare-Project/
├── app/
│   ├── app.py                            # Final 6-step Streamlit web application
│   └── .streamlit/
│       └── secrets.toml.example          # Template for Groq API key
├── notebooks/
│   └── final_training.ipynb              # Final MobileNetV2 + SVM/RF ensemble notebook (85.83% acc)
├── data/
│   └── ingredients.csv                   # Curated dermatology condition-to-ingredient knowledge base
├── experiments/
│   ├── training_experiments.ipynb        # Earlier Raw-SVM, PCA, and HOG Multi-Label experiments
│   ├── app_v1.py                         # Early HOG multi-label Streamlit prototype
│   └── test_new_model.py                 # Inference script for multi-angle external test dataset
├── requirements.txt                      # Python dependencies
├── .gitignore                            # Excludes raw facial images, large models, zips, and secrets
└── README.md
```

---

## Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model (Optional)
Prepare a folder of class subdirectories (`acne`, `blackheads`, `clear skin`, `dark spots`, `whiteheads`, `wrinkles`) at `data/selected_skin_dataset_balanced` and run [`notebooks/final_training.ipynb`](notebooks/final_training.ipynb). This exports:
- `lastt_cnn_feature_model.pkl`
- `class_names.pkl`
- `img_size.pkl`

### 3. Configure API Key for Dr. Glow Chatbot (Optional)
Copy `app/.streamlit/secrets.toml.example` to `app/.streamlit/secrets.toml` and add your Groq API key:
```toml
GROQ_API_KEY = "your_actual_groq_api_key"
```

### 4. Run the Streamlit App
Place the exported `.pkl` model files and skincare product CSVs (`korean.csv`, `skinsort.csv`, `skincare_products_clean.csv`, or `Skinsafe.zip`) inside `app/` and launch:
```bash
cd app
streamlit run app.py
```

---

## Team 

This project was developed collaboratively by a team of 4 students for our **Spring 2026 Machine Learning** course:

- **Judy Eldahrawy** 
- **Mariam Elgharib**
- **Salma Haitham**
- **Farida Hany**

---

## Tech Stack
- **Machine Learning & Computer Vision:** TensorFlow / Keras (`MobileNetV2`), scikit-learn (`SVC`, `RandomForestClassifier`, `VotingClassifier`, `TfidfVectorizer`, `NearestNeighbors`, `PCA`), OpenCV, scikit-image (HOG), NumPy, Pandas, Joblib
- **Web App & LLM Integration:** Streamlit, Pillow, Groq API (`llama-3.1-8b-instant`)
