import os
import zipfile
import streamlit as st
import pandas as pd
import numpy as np
import cv2
import joblib
from PIL import Image
from groq import Groq

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer


# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="AI Skincare Routine Recommender",
    page_icon="🧴",
    layout="wide"
)


# =========================
# CUSTOM UI STYLE
# =========================

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #fff7f2 0%, #fff0f6 45%, #f7f2ff 100%);
    }

    h1, h2, h3 {
        color: #5f2d54;
        font-family: 'Trebuchet MS', sans-serif;
    }

    .main-title {
        font-size: 46px;
        font-weight: 800;
        text-align: center;
        color: #5f2d54;
        margin-bottom: 6px;
    }

    .subtitle {
        text-align: center;
        color: #6b5b66;
        font-size: 18px;
        margin-bottom: 28px;
    }

    .step-card {
        background: rgba(255,255,255,0.92);
        padding: 26px;
        border-radius: 22px;
        box-shadow: 0 8px 24px rgba(95, 45, 84, 0.10);
        border: 1px solid rgba(255,255,255,0.8);
        margin-bottom: 22px;
    }

    .step-title {
        background: linear-gradient(90deg, #ffd8e8, #f3e6ff);
        padding: 16px 20px;
        border-radius: 18px;
        color: #5f2d54;
        font-size: 26px;
        font-weight: 800;
        margin: 18px 0 18px 0;
        box-shadow: 0 5px 18px rgba(95,45,84,0.08);
    }

    .prediction-pill {
        display: inline-block;
        background: #ffe3ef;
        color: #5f2d54;
        padding: 9px 17px;
        margin: 5px 7px 5px 0;
        border-radius: 999px;
        font-weight: 700;
        border: 1px solid #ffc2dd;
    }

    .mini-card {
        background: white;
        padding: 18px;
        border-radius: 18px;
        box-shadow: 0 5px 18px rgba(0,0,0,0.06);
        margin-bottom: 14px;
        border-left: 6px solid #d86ba6;
    }

    .product-card {
        background: white;
        padding: 22px;
        border-radius: 20px;
        box-shadow: 0 6px 18px rgba(0,0,0,0.08);
        margin-bottom: 18px;
        border: 1px solid #f4dce8;
    }

    .muted {
        color: #746a70;
        font-size: 15px;
    }

    div.stButton > button {
        border-radius: 999px;
        border: 0;
        padding: 0.65rem 1.2rem;
        background: linear-gradient(90deg, #d86ba6, #8f6ed5);
        color: white;
        font-weight: 700;
    }

    div.stButton > button:hover {
        color: white;
        filter: brightness(1.05);
        transform: translateY(-1px);
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class='main-title'>✨ AI Skincare Routine Assistant</div>
    <div class='subtitle'>Upload photos, confirm skin concerns, set preferences, and receive a personalized routine.</div>
    """,
    unsafe_allow_html=True
)


# =========================
# SESSION STATE
# =========================

if "step" not in st.session_state:
    st.session_state.step = 1

if "camera_images" not in st.session_state:
    st.session_state.camera_images = []

if "uploaded_images" not in st.session_state:
    st.session_state.uploaded_images = []

if "predicted_conditions" not in st.session_state:
    st.session_state.predicted_conditions = None

if "confirmed_conditions" not in st.session_state:
    st.session_state.confirmed_conditions = []

if "preferences" not in st.session_state:
    st.session_state.preferences = {}

if "routine" not in st.session_state:
    st.session_state.routine = None

if "ranked_products" not in st.session_state:
    st.session_state.ranked_products = pd.DataFrame()

if "target_ingredients" not in st.session_state:
    st.session_state.target_ingredients = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# =========================
# SIDEBAR NAVIGATION
# =========================

st.sidebar.title("🧴 Skin Assistant")
st.sidebar.markdown("---")

steps = {
    1: "📸 Upload Photos",
    2: "🧠 AI Analysis",
    3: "✅ Validation",
    4: "⚙️ Preferences",
    5: "✨ Routine",
    6: "🛍 Products"
}

for step_number, label in steps.items():
    if st.sidebar.button(label, use_container_width=True):
        st.session_state.step = step_number
        st.rerun()

progress_value = (st.session_state.step - 1) / 5
st.sidebar.progress(progress_value)
st.sidebar.caption(f"Step {st.session_state.step} of 6")


# =========================
# LOAD MODEL
# =========================

@st.cache_resource
def load_model():
    model = joblib.load("lastt_cnn_feature_model.pkl")
    class_names = joblib.load("class_names.pkl")
    img_size = joblib.load("img_size.pkl")

    feature_extractor = MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(img_size, img_size, 3)
    )

    return model, feature_extractor, class_names, img_size


model, feature_extractor, class_names, IMG_SIZE = load_model()


# =========================
# FILE HELPERS
# =========================

def first_existing_file(possible_names):
    for name in possible_names:
        if os.path.exists(name):
            return name
    return None


def normalize_products(df):
    required_columns = [
        "product_name",
        "brand",
        "product_type",
        "ingredients",
        "price",
        "origin"
    ]

    for col in required_columns:
        if col not in df.columns:
            df[col] = "Unknown"

    df = df[required_columns]
    df = df.dropna(subset=["product_name", "ingredients"])

    df["product_name"] = df["product_name"].astype(str)
    df["brand"] = df["brand"].astype(str)
    df["product_type"] = df["product_type"].astype(str).str.lower()
    df["ingredients"] = df["ingredients"].astype(str).str.lower()
    df["origin"] = df["origin"].astype(str)

    return df


def normalize_product_type(x):
    x = str(x).lower()

    if any(word in x for word in [
        "cleanser", "wash", "foam", "cleansing", "facial wash", "face wash"
    ]):
        return "cleanser"

    if any(word in x for word in [
        "cream", "moisturizer", "moisturiser", "lotion", "gel cream", "hydrating cream", "emulsion"
    ]):
        return "moisturizer"

    if any(word in x for word in [
        "spf", "sunscreen", "sun cream", "sunblock", "uv"
    ]):
        return "sunscreen"

    if any(word in x for word in [
        "serum", "ampoule", "treatment", "essence"
    ]):
        return "treatment"

    if any(word in x for word in [
        "toner", "exfoliant", "aha", "bha", "pad", "peeling"
    ]):
        return "toner"

    return x


# =========================
# LOAD PRODUCT DATASETS
# =========================

@st.cache_data
def load_products():
    all_products = []

    korean_file = first_existing_file(["korean.csv", "korean(1).csv", "korean (1).csv"])
    if korean_file:
        try:
            korean = pd.read_csv(korean_file)
            korean = korean.rename(columns={
                "Name": "product_name",
                "Brand": "brand",
                "Label": "product_type",
                "Ingredients": "ingredients",
                "Price": "price"
            })
            korean["origin"] = "Korean"
            all_products.append(normalize_products(korean))
        except Exception as e:
            st.warning(f"{korean_file} could not be loaded: {e}")

    skinsort_file = first_existing_file(["skinsort.csv", "skinsort(1).csv", "skinsort (1).csv"])
    if skinsort_file:
        try:
            skinsort = pd.read_csv(skinsort_file)
            skinsort = skinsort.rename(columns={
                "name": "product_name",
                "type": "product_type",
                "ingridients": "ingredients"
            })

            if "price" not in skinsort.columns:
                skinsort["price"] = np.nan

            skinsort["origin"] = skinsort["country"] if "country" in skinsort.columns else "International"
            all_products.append(normalize_products(skinsort))
        except Exception as e:
            st.warning(f"{skinsort_file} could not be loaded: {e}")

    skinsafe_zip = first_existing_file([
        "Skinsafe.zip", "Skinsafe (1).zip", "SkinSAFE.zip", "SkinSAFE (1).zip"
    ])
    if skinsafe_zip:
        try:
            skinsafe_parts = []
            with zipfile.ZipFile(skinsafe_zip, "r") as zip_ref:
                csv_files = [name for name in zip_ref.namelist() if name.lower().endswith(".csv")]
                for csv_name in csv_files:
                    with zip_ref.open(csv_name) as file:
                        part = pd.read_csv(file)
                        part = part.rename(columns={
                            "name": "product_name",
                            "product": "product_name",
                            "product_name": "product_name",
                            "brand": "brand",
                            "category": "product_type",
                            "type": "product_type",
                            "ingredients": "ingredients"
                        })
                        if "price" not in part.columns:
                            part["price"] = np.nan
                        part["origin"] = "SkinSAFE"
                        skinsafe_parts.append(normalize_products(part))

            if len(skinsafe_parts) > 0:
                all_products.append(pd.concat(skinsafe_parts, ignore_index=True))
        except Exception as e:
            st.warning(f"{skinsafe_zip} could not be loaded: {e}")

    clean_file = first_existing_file(["skincare_products_clean.csv"])
    if clean_file:
        try:
            clean = pd.read_csv(clean_file)
            clean = clean.rename(columns={"clean_ingreds": "ingredients"})
            if "brand" not in clean.columns:
                clean["brand"] = "Unknown"
            if "origin" not in clean.columns:
                clean["origin"] = "International"
            all_products.append(normalize_products(clean))
        except Exception as e:
            st.warning(f"{clean_file} could not be loaded: {e}")

    if len(all_products) == 0:
        st.error("No product datasets could be loaded.")
        return pd.DataFrame()

    products = pd.concat(all_products, ignore_index=True)
    products = products.drop_duplicates(subset=["product_name", "brand", "ingredients"])
    products["product_type"] = products["product_type"].apply(normalize_product_type)

    return products


products_df = load_products()


# =========================
# LOAD CONDITION-INGREDIENT DATASET
# =========================

@st.cache_data
def load_condition_knowledge():
    csv_path = first_existing_file(["ingredients.csv", "data/ingredients.csv", "../data/ingredients.csv"])
    if csv_path:
        try:
            return pd.read_csv(csv_path)
        except Exception:
            pass
    try:
        return pd.read_excel("ingredients.xlsx")
    except Exception:
        return pd.DataFrame()


knowledge_df = load_condition_knowledge()


# =========================
# INGREDIENT KNOWLEDGE
# =========================

APP_TO_KNOWLEDGE_CONDITION = {
    "acne": ["Cystic acne", "Inflammatory acne", "Acne vulgaris"],
    "blackheads": ["Blackheads"],
    "whiteheads": ["Closed comedones"],
    "dark spots": ["Post-inflammatory hyperpigmentation (PIH)"],
    "wrinkles": ["Wrinkles"],
    "clear skin": []
}

FALLBACK_INGREDIENTS = {
    "acne": ["salicylic acid", "benzoyl peroxide", "niacinamide", "zinc", "tea tree", "azelaic acid"],
    "blackheads": ["salicylic acid", "glycolic acid", "lactic acid", "retinol", "niacinamide"],
    "whiteheads": ["salicylic acid", "retinoid", "niacinamide", "azelaic acid"],
    "dark spots": ["vitamin c", "niacinamide", "alpha arbutin", "azelaic acid", "kojic acid", "glycolic acid"],
    "wrinkles": ["retinol", "peptides", "hyaluronic acid", "vitamin c", "ceramide", "collagen"],
    "clear skin": []
}

EXTRA_INGREDIENTS = {
    "acne": ["adapalene", "sulfur", "clindamycin", "green tea", "centella"],
    "blackheads": ["bha", "charcoal", "clay"],
    "whiteheads": ["mandelic acid", "retinal", "retinoid"],
    "dark spots": ["tranexamic acid", "licorice root", "ferulic acid", "arbutin"],
    "wrinkles": ["bakuchiol", "matrixyl", "coenzyme q10", "peptides"],
    "clear skin": []
}

ROUTINE_DEFAULT_INGREDIENTS = {
    "Cleanser": ["glycerin", "panthenol", "ceramide", "green tea", "aloe", "centella"],
    "Treatment / Serum": ["niacinamide", "hyaluronic acid", "panthenol", "centella", "green tea"],
    "Moisturizer": ["glycerin", "hyaluronic acid", "ceramide", "squalane", "panthenol", "aloe", "centella"],
    "Sunscreen": ["zinc oxide", "titanium dioxide", "avobenzone", "octocrylene", "octinoxate", "homosalate", "uv filter", "spf", "sunscreen"],
    "Toner / Exfoliant": ["niacinamide", "panthenol", "salicylic acid", "glycolic acid", "lactic acid"]
}

SKIN_TYPE_INGREDIENTS = {
    "Oily": ["niacinamide", "zinc", "salicylic acid", "green tea"],
    "Dry": ["hyaluronic acid", "glycerin", "ceramide", "squalane"],
    "Combination": ["niacinamide", "hyaluronic acid", "panthenol"],
    "Sensitive": ["centella", "panthenol", "aloe", "ceramide"],
    "Normal": ["glycerin", "niacinamide", "hyaluronic acid"],
    "Not sure": []
}

NATURAL_INGREDIENTS = ["aloe", "green tea", "centella", "licorice", "tea tree", "chamomile"]
ACTIVE_INGREDIENTS = ["retinol", "retinal", "retinoid", "salicylic acid", "benzoyl peroxide", "azelaic acid", "vitamin c", "glycolic acid"]
PREGNANCY_AVOID_TERMS = ["retinol", "retinal", "retinoid", "retinyl", "adapalene", "tretinoin"]
FRAGRANCE_TERMS = ["fragrance", "parfum", "perfume"]

COMMON_AVOID_INGREDIENTS = [
    "fragrance", "alcohol", "essential oil", "paraben", "silicone", "retinol", "retinal", "retinoid",
    "benzoyl peroxide", "salicylic acid", "sulfate", "lanolin"
]

COMMON_PREFERRED_INGREDIENTS = [
    "niacinamide", "hyaluronic acid", "ceramide", "vitamin c", "retinol", "salicylic acid", "centella",
    "aloe", "azelaic acid", "panthenol", "green tea", "squalane"
]


# =========================
# IMAGE PREPROCESSING
# =========================

def preprocess_skin_image(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    if len(img.shape) == 3 and img.shape[-1] == 4:
        img = img[:, :, :3]

    img_yuv = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
    img = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)

    return img


def preprocess_image(image):
    image = np.array(image)
    image = preprocess_skin_image(image)
    image = np.expand_dims(image, axis=0)
    image = preprocess_input(image)
    features = feature_extractor.predict(image, verbose=0)
    return features


# =========================
# MODEL PREDICTION
# =========================

def predict_skin_conditions(image, condition_threshold=0.30, clear_threshold=0.50, top_k=3):
    processed_image = preprocess_image(image)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(processed_image)[0]

        clear_index = None
        for i, name in enumerate(class_names):
            if name.lower() == "clear skin":
                clear_index = i
                break

        if clear_index is not None and probabilities[clear_index] >= clear_threshold:
            return [("clear skin", float(probabilities[clear_index]))]

        predicted_conditions = []
        for i, prob in enumerate(probabilities):
            condition = class_names[i]
            if condition.lower() == "clear skin":
                continue
            if prob >= condition_threshold:
                predicted_conditions.append((condition, float(prob)))

        if len(predicted_conditions) == 0:
            non_clear_indices = [i for i, name in enumerate(class_names) if name.lower() != "clear skin"]
            best_index = max(non_clear_indices, key=lambda i: probabilities[i])
            predicted_conditions.append((class_names[best_index], float(probabilities[best_index])))

        predicted_conditions = sorted(predicted_conditions, key=lambda x: x[1], reverse=True)[:top_k]
        return predicted_conditions

    prediction = model.predict(processed_image)[0]
    return [(class_names[prediction], 1.0)]


def combine_predictions(images, condition_threshold=0.30, clear_threshold=0.50, top_k=3):
    combined_scores = {}

    for image in images:
        predictions = predict_skin_conditions(
            image,
            condition_threshold=condition_threshold,
            clear_threshold=clear_threshold,
            top_k=top_k
        )

        for condition, score in predictions:
            combined_scores[condition] = max(combined_scores.get(condition, 0), score)

    if len(combined_scores) == 0:
        return []

    non_clear = {condition: score for condition, score in combined_scores.items() if condition.lower() != "clear skin"}
    clear_score = combined_scores.get("clear skin", 0)

    if len(non_clear) == 0 and clear_score > 0:
        return [("clear skin", clear_score)]

    if len(non_clear) > 0:
        combined_scores.pop("clear skin", None)

    return sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]


# =========================
# INGREDIENT FUNCTIONS
# =========================

def get_target_ingredients_multiple(conditions):
    all_ingredients = []

    for app_condition in conditions:
        app_condition_lower = app_condition.lower()
        mapped_conditions = APP_TO_KNOWLEDGE_CONDITION.get(app_condition_lower, [])
        condition_ingredients = []

        if not knowledge_df.empty and len(mapped_conditions) > 0:
            for knowledge_condition in mapped_conditions:
                rows = knowledge_df[
                    knowledge_df["Condition"].astype(str).str.lower() == knowledge_condition.lower()
                ]

                for _, row in rows.iterrows():
                    ingredients_text = str(row["Recommended Ingredients"])
                    ingredients = [ing.strip().lower() for ing in ingredients_text.split(",") if ing.strip() != ""]
                    condition_ingredients.extend(ingredients)

        all_ingredients.extend(condition_ingredients)
        all_ingredients.extend(FALLBACK_INGREDIENTS.get(app_condition_lower, []))
        all_ingredients.extend(EXTRA_INGREDIENTS.get(app_condition_lower, []))

    return list(dict.fromkeys(all_ingredients))


def ingredient_match_score(product_ingredients, target_ingredients):
    score = 0
    matched = []

    for ingredient in target_ingredients:
        if ingredient.lower() in product_ingredients:
            score += 1
            matched.append(ingredient)

    return score, matched


def preferred_ingredient_boost(product_ingredients, preferred_ingredients):
    return sum(0.5 for ingredient in preferred_ingredients if ingredient.lower() in product_ingredients)


def style_boost(product_ingredients, ingredient_style):
    if ingredient_style == "Natural-focused":
        return sum(0.3 for ing in NATURAL_INGREDIENTS if ing in product_ingredients)
    if ingredient_style == "Active/clinical-focused":
        return sum(0.3 for ing in ACTIVE_INGREDIENTS if ing in product_ingredients)
    return 0


# =========================
# FILTERING
# =========================

def apply_user_filters(products, origin_preference, min_budget, max_budget, avoid_ingredients, fragrance_free, pregnancy_safe):
    filtered = products.copy()

    if origin_preference == "Korean":
        filtered = filtered[filtered["origin"].str.lower().str.contains("korea|korean", na=False)]
    elif origin_preference == "Egyptian":
        filtered = filtered[filtered["origin"].str.lower().str.contains("egypt|egyptian", na=False)]
    elif origin_preference == "International":
        filtered = filtered[~filtered["origin"].str.lower().str.contains("egypt|egyptian|korea|korean", na=False)]

    filtered["price_numeric"] = pd.to_numeric(filtered["price"], errors="coerce")
    filtered = filtered[
        (filtered["price_numeric"].isna()) |
        ((filtered["price_numeric"] >= min_budget) & (filtered["price_numeric"] <= max_budget))
    ]

    all_avoid_terms = list(avoid_ingredients)

    if fragrance_free:
        all_avoid_terms.extend(FRAGRANCE_TERMS)

    if pregnancy_safe:
        all_avoid_terms.extend(PREGNANCY_AVOID_TERMS)

    for term in all_avoid_terms:
        filtered = filtered[~filtered["ingredients"].str.contains(term, case=False, na=False)]

    return filtered


# =========================
# RECOMMENDER
# =========================

def build_knn_recommender(products, target_ingredients):
    products = products.copy()

    if len(products) == 0:
        return products

    target_text = " ".join(target_ingredients)
    if target_text.strip() == "":
        return products.iloc[0:0].copy()

    corpus = products["ingredients"].tolist()
    corpus.append(target_text)

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)

    product_vectors = tfidf_matrix[:-1]
    target_vector = tfidf_matrix[-1]

    knn = NearestNeighbors(n_neighbors=min(50, len(products)), metric="cosine")
    knn.fit(product_vectors)

    distances, indices = knn.kneighbors(target_vector)

    recommended = products.iloc[indices[0]].copy()
    recommended["knn_distance"] = distances[0]
    recommended["knn_similarity"] = 1 - recommended["knn_distance"]

    return recommended


def rank_products(products, target_ingredients, preferred_ingredients, ingredient_style):
    products = products.copy()

    if len(products) == 0:
        return products

    ingredient_scores = []
    matched_ingredients = []
    preference_boosts = []
    style_boosts = []

    for ingredients in products["ingredients"]:
        score, matched = ingredient_match_score(ingredients, target_ingredients)
        ingredient_scores.append(score)
        matched_ingredients.append(", ".join(matched))
        preference_boosts.append(preferred_ingredient_boost(ingredients, preferred_ingredients))
        style_boosts.append(style_boost(ingredients, ingredient_style))

    products["ingredient_score"] = ingredient_scores
    products["matched_ingredients"] = matched_ingredients
    products["preference_boost"] = preference_boosts
    products["style_boost"] = style_boosts

    if "knn_similarity" not in products.columns:
        products["knn_similarity"] = 0

    products["final_score"] = (
        0.65 * products["ingredient_score"] +
        0.25 * products["knn_similarity"] +
        products["preference_boost"] +
        products["style_boost"]
    )

    products = products[
        (products["ingredient_score"] > 0) |
        (products["preference_boost"] > 0) |
        (products["style_boost"] > 0)
    ]

    return products.sort_values(by="final_score", ascending=False)


# =========================
# ROUTINE GENERATION
# =========================

def get_routine_steps(routine_complexity):
    cleanser_keywords = ["cleanser", "cleanse", "face wash", "facial wash", "wash", "foam", "cleansing", "gel cleanser", "foam cleanser"]
    moisturizer_keywords = ["moisturizer", "moisturiser", "cream", "lotion", "gel cream", "emulsion", "hydrating cream"]
    sunscreen_keywords = ["sunscreen", "sun cream", "spf", "uv", "sunblock", "sun protection"]
    treatment_keywords = ["serum", "treatment", "ampoule", "essence", "spot treatment", "acne treatment"]
    toner_keywords = ["toner", "exfoliant", "aha", "bha", "pad", "peeling"]

    if routine_complexity == "Simple":
        return {
            "Cleanser": cleanser_keywords,
            "Moisturizer": moisturizer_keywords,
            "Sunscreen": sunscreen_keywords
        }

    if routine_complexity == "Advanced":
        return {
            "Cleanser": cleanser_keywords,
            "Toner / Exfoliant": toner_keywords,
            "Treatment / Serum": treatment_keywords,
            "Moisturizer": moisturizer_keywords,
            "Sunscreen": sunscreen_keywords
        }

    return {
        "Cleanser": cleanser_keywords,
        "Treatment / Serum": treatment_keywords,
        "Moisturizer": moisturizer_keywords,
        "Sunscreen": sunscreen_keywords
    }


def generate_routine(
    conditions,
    origin_preference,
    min_budget,
    max_budget,
    skin_type,
    avoid_ingredients,
    preferred_ingredients,
    routine_complexity,
    ingredient_style,
    fragrance_free,
    pregnancy_safe
):
    conditions_lower = [c.lower() for c in conditions]

    if "clear skin" in conditions_lower:
        condition_ingredients = []
    else:
        condition_ingredients = get_target_ingredients_multiple(conditions)

    skin_type_ingredients = SKIN_TYPE_INGREDIENTS.get(skin_type, [])

    filtered_products = apply_user_filters(
        products_df,
        origin_preference,
        min_budget,
        max_budget,
        avoid_ingredients,
        fragrance_free,
        pregnancy_safe
    )

    routine_steps = get_routine_steps(routine_complexity)

    routine = {}
    all_ranked_products = []

    for step, type_keywords in routine_steps.items():
        step_ingredients = list(dict.fromkeys(
            condition_ingredients +
            ROUTINE_DEFAULT_INGREDIENTS.get(step, []) +
            skin_type_ingredients +
            preferred_ingredients
        ))

        step_products = filtered_products[
            filtered_products["product_type"]
            .fillna("")
            .str.lower()
            .str.contains("|".join(type_keywords), regex=True, na=False)
        ].copy()

        if len(step_products) == 0:
            routine[step] = None
            continue

        knn_products = build_knn_recommender(step_products, step_ingredients)
        ranked_step_products = rank_products(knn_products, step_ingredients, preferred_ingredients, ingredient_style)

        if len(ranked_step_products) > 0:
            routine[step] = ranked_step_products.iloc[0]
            ranked_step_products["routine_step"] = step
            all_ranked_products.append(ranked_step_products)
        else:
            routine[step] = None

    ranked_products = pd.concat(all_ranked_products, ignore_index=True) if len(all_ranked_products) > 0 else pd.DataFrame()

    if len(ranked_products) > 0:
        ranked_products = ranked_products.sort_values(by="final_score", ascending=False)

    target_ingredients = list(dict.fromkeys(
        condition_ingredients +
        skin_type_ingredients +
        preferred_ingredients +
        ROUTINE_DEFAULT_INGREDIENTS["Cleanser"] +
        ROUTINE_DEFAULT_INGREDIENTS["Treatment / Serum"] +
        ROUTINE_DEFAULT_INGREDIENTS["Moisturizer"] +
        ROUTINE_DEFAULT_INGREDIENTS["Sunscreen"]
    ))

    return routine, ranked_products, target_ingredients


# =========================
# AGENTIC LLM INTEGRATION
# =========================

def generate_system_prompt(conditions, skin_type, routine_products):
    return f"""
    You are Dr. Glow, an expert AI Dermatologist. 
    Your patient has the following skin conditions: {conditions}.
    Their skin type is: {skin_type}.
    
    My system has recommended the following products for them:
    {routine_products}
    
    Be friendly, professional, and concise. Your goal is to explain why this routine works, 
    answer any questions they have about the ingredients, and give personalized lifestyle tips.
    Do not use bold formatting excessively. Keep responses to 1-2 short paragraphs.
    """

def chat_with_agent(messages):
    client = Groq(api_key=st.secrets["GROQ_API_KEY"])
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages,
        temperature=0.7
    )
    return response.choices[0].message.content


# =========================
# UI STEP 1 — UPLOAD
# =========================

if st.session_state.step == 1:
    st.markdown("<div class='step-title'>📸 Step 1 — Upload Your Skin Photos</div>", unsafe_allow_html=True)
    st.markdown("<div class='step-card'>", unsafe_allow_html=True)

    st.write("Upload multiple images from different angles for a better analysis.")

    input_method = st.radio("Choose input method:", ["Upload Photos", "Open Camera"])

    images = []

    if input_method == "Upload Photos":
        uploaded_files = st.file_uploader(
            "Upload one or more skin images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True
        )

        if uploaded_files:
            images = [Image.open(file) for file in uploaded_files]
            st.session_state.uploaded_images = images

    elif input_method == "Open Camera":
        camera_file = st.camera_input("Take a skin photo")

        if camera_file is not None:
            if st.button("Add Camera Photo"):
                st.session_state.camera_images.append(Image.open(camera_file))
                st.success("Photo added.")
                st.rerun()

        images = st.session_state.camera_images

        if len(images) > 0 and st.button("Clear Camera Photos"):
            st.session_state.camera_images = []
            st.session_state.predicted_conditions = None
            st.rerun()

    if input_method == "Upload Photos":
        images = st.session_state.uploaded_images

    if len(images) > 0:
        st.write("### Selected Images")
        cols = st.columns(min(3, len(images)))

        for i, img in enumerate(images):
            with cols[i % len(cols)]:
                st.image(img, caption=f"Image {i+1}", use_container_width=True)

        if st.button("✨ Submit Photos & Analyze"):
            st.session_state.analysis_images = images
            st.session_state.step = 2
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# =========================
# UI STEP 2 — ANALYSIS
# =========================

if st.session_state.step == 2:
    st.markdown("<div class='step-title'>🧠 Step 2 — AI Skin Analysis</div>", unsafe_allow_html=True)
    st.markdown("<div class='step-card'>", unsafe_allow_html=True)

    images = st.session_state.get("analysis_images", [])

    if len(images) == 0:
        st.warning("Please upload images first.")
        if st.button("Back to Upload"):
            st.session_state.step = 1
            st.rerun()
    else:
        with st.spinner("Analyzing your skin images..."):
            predicted_conditions = combine_predictions(
                images,
                condition_threshold=0.30,
                clear_threshold=0.50,
                top_k=3
            )
            st.session_state.predicted_conditions = predicted_conditions

        st.success("Analysis completed.")
        st.write("### Suggested condition(s)")

        for condition, prob in predicted_conditions:
            st.markdown(
                f"<span class='prediction-pill'>{condition} ({prob*100:.1f}%)</span>",
                unsafe_allow_html=True
            )

        if predicted_conditions and predicted_conditions[0][1] < 0.50:
            st.warning("The model confidence is low. Please confirm the correct conditions manually in the next step.")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("⬅ Back"):
                st.session_state.step = 1
                st.rerun()
        with col2:
            if st.button("Continue to Validation ➡"):
                st.session_state.step = 3
                st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# =========================
# UI STEP 3 — VALIDATION
# =========================

if st.session_state.step == 3:
    st.markdown("<div class='step-title'>✅ Step 3 — Confirm Skin Concerns</div>", unsafe_allow_html=True)
    st.markdown("<div class='step-card'>", unsafe_allow_html=True)

    predicted_conditions = st.session_state.predicted_conditions or []
    default_conditions = [condition for condition, _ in predicted_conditions]

    st.info("If clear skin is selected, it cannot be combined with other skin concerns.")

    confirmed_conditions = st.multiselect(
        "Select one or more skin conditions:",
        class_names,
        default=default_conditions
    )

    if "clear skin" in [c.lower() for c in confirmed_conditions] and len(confirmed_conditions) > 1:
        st.warning("Clear skin cannot be combined with other skin concerns.")
    else:
        st.session_state.confirmed_conditions = confirmed_conditions

    col1, col2 = st.columns(2)
    with col1:
        if st.button("⬅ Back"):
            st.session_state.step = 2
            st.rerun()
    with col2:
        if st.button("Continue to Preferences ➡"):
            if len(confirmed_conditions) == 0:
                st.warning("Please select at least one condition.")
            elif "clear skin" in [c.lower() for c in confirmed_conditions] and len(confirmed_conditions) > 1:
                st.warning("Please select either clear skin only or specific skin concerns.")
            else:
                st.session_state.confirmed_conditions = confirmed_conditions
                st.session_state.step = 4
                st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# =========================
# UI STEP 4 — PREFERENCES
# =========================

if st.session_state.step == 4:
    st.markdown("<div class='step-title'>⚙️ Step 4 — Customize Preferences</div>", unsafe_allow_html=True)
    st.markdown("<div class='step-card'>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        origin_preference = st.selectbox("Product origin preference:", ["Any", "Korean", "Egyptian", "International"])
        skin_type = st.selectbox("Skin type:", ["Not sure", "Oily", "Dry", "Combination", "Sensitive", "Normal"])
        routine_complexity = st.selectbox("Routine complexity:", ["Simple", "Standard", "Advanced"])
        ingredient_style = st.selectbox("Ingredient preference:", ["No preference", "Natural-focused", "Active/clinical-focused"])

    with col2:
        min_budget, max_budget = st.slider("Budget range:", min_value=0, max_value=5000, value=(0, 1500), step=50)
        fragrance_free = st.checkbox("Fragrance-free products only")
        pregnancy_safe = st.checkbox("Avoid retinoids / pregnancy-sensitive ingredients")

    avoid_ingredients = st.multiselect("Ingredients you want to avoid:", COMMON_AVOID_INGREDIENTS)
    preferred_ingredients = st.multiselect("Preferred ingredients:", COMMON_PREFERRED_INGREDIENTS)

    st.session_state.preferences = {
        "origin_preference": origin_preference,
        "min_budget": min_budget,
        "max_budget": max_budget,
        "skin_type": skin_type,
        "avoid_ingredients": avoid_ingredients,
        "preferred_ingredients": preferred_ingredients,
        "routine_complexity": routine_complexity,
        "ingredient_style": ingredient_style,
        "fragrance_free": fragrance_free,
        "pregnancy_safe": pregnancy_safe
    }

    col1, col2 = st.columns(2)
    with col1:
        if st.button("⬅ Back"):
            st.session_state.step = 3
            st.rerun()
    with col2:
        if st.button("✨ Generate Routine"):
            prefs = st.session_state.preferences
            routine, ranked_products, target_ingredients = generate_routine(
                st.session_state.confirmed_conditions,
                prefs["origin_preference"],
                prefs["min_budget"],
                prefs["max_budget"],
                prefs["skin_type"],
                prefs["avoid_ingredients"],
                prefs["preferred_ingredients"],
                prefs["routine_complexity"],
                prefs["ingredient_style"],
                prefs["fragrance_free"],
                prefs["pregnancy_safe"]
            )

            st.session_state.routine = routine
            st.session_state.ranked_products = ranked_products
            st.session_state.target_ingredients = target_ingredients
            st.session_state.step = 5
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# =========================
# UI STEP 5 — ROUTINE
# =========================

if st.session_state.step == 5:
    st.markdown("<div class='step-title'>✨ Step 5 — Personalized Routine</div>", unsafe_allow_html=True)

    routine = st.session_state.routine
    target_ingredients = st.session_state.target_ingredients

    if routine is None:
        st.warning("Please generate a routine first.")
        if st.button("Back to Preferences"):
            st.session_state.step = 4
            st.rerun()
    else:
        st.markdown("<div class='step-card'>", unsafe_allow_html=True)
        st.write("### Recommended Ingredients")
        st.write(", ".join(target_ingredients) if target_ingredients else "No ingredient mapping found.")
        st.markdown("</div>", unsafe_allow_html=True)

        for step, product in routine.items():
            st.markdown("<div class='product-card'>", unsafe_allow_html=True)
            st.subheader(step)

            if product is not None:
                st.write(f"**Product:** {product['product_name']}")
                st.write(f"**Brand:** {product['brand']}")
                st.write(f"**Type:** {product['product_type']}")
                st.write(f"**Origin:** {product['origin']}")
                st.write(f"**Matched ingredients:** {product['matched_ingredients']}")
                st.write(f"**Score:** {product['final_score']:.4f}")
                st.write(f"**Price:** {product['price']}")
            else:
                st.warning("No suitable product found for this step with the selected filters.")

            st.markdown("</div>", unsafe_allow_html=True)

        # --- NEW CODE: AI Dermatologist Chatbot ---
        routine_text = ""
        for step_name, product in routine.items():
            if product is not None:
                routine_text += f"- {step_name}: {product['product_name']} by {product['brand']}\n"
        
        st.write("---")
        st.write("### 💬 Chat with Dr. Glow (AI Dermatologist)")
        
        # Display chat history
        for msg in st.session_state.chat_history:
            if msg["role"] != "system":
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])
        
        # Chat input
        if prompt := st.chat_input("Ask about your routine, ingredients, or skin care tips..."):
            if "GROQ_API_KEY" in st.secrets and st.secrets["GROQ_API_KEY"] != "YOUR_API_KEY_HERE":
                # Initialize system prompt if chat is empty
                if len(st.session_state.chat_history) == 0:
                    sys_prompt = generate_system_prompt(
                        st.session_state.confirmed_conditions,
                        st.session_state.preferences["skin_type"],
                        routine_text
                    )
                    st.session_state.chat_history.append({"role": "system", "content": sys_prompt})
                
                # Append user message
                st.session_state.chat_history.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.write(prompt)
                
                # Get AI response
                with st.chat_message("assistant"):
                    with st.spinner("Dr. Glow is typing..."):
                        try:
                            ai_response = chat_with_agent(st.session_state.chat_history)
                            st.write(ai_response)
                            st.session_state.chat_history.append({"role": "assistant", "content": ai_response})
                        except Exception as e:
                            st.error(f"Error connecting to AI: {e}")
            else:
                st.warning("Please add your Groq API Key to `.streamlit/secrets.toml` to use the chatbot.")
        # ----------------------------------

        col1, col2 = st.columns(2)
        with col1:
            if st.button("⬅ Back"):
                st.session_state.step = 4
                st.rerun()
        with col2:
            if st.button("View Top Products ➡"):
                st.session_state.step = 6
                st.rerun()


# =========================
# UI STEP 6 — PRODUCTS
# =========================

if st.session_state.step == 6:
    st.markdown("<div class='step-title'>🛍 Step 6 — Top Matching Products</div>", unsafe_allow_html=True)
    st.markdown("<div class='step-card'>", unsafe_allow_html=True)

    ranked_products = st.session_state.ranked_products

    if ranked_products is not None and len(ranked_products) > 0:
        display_columns = [
            "routine_step",
            "product_name",
            "brand",
            "product_type",
            "origin",
            "matched_ingredients",
            "ingredient_score",
            "knn_similarity",
            "preference_boost",
            "style_boost",
            "final_score",
            "price"
        ]

        existing_columns = [col for col in display_columns if col in ranked_products.columns]
        st.dataframe(ranked_products[existing_columns].head(30), use_container_width=True)
    else:
        st.warning("No matching products found.")

    if st.button("⬅ Back to Routine"):
        st.session_state.step = 5
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)
