import streamlit as st
import pandas as pd
import numpy as np
import cv2
import joblib
from PIL import Image

from skimage.feature import hog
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

st.title("🧴 AI Personalized Skincare Routine Recommender")
st.write(
    "This system predicts skin condition using a HOG feature extractor "
    "and an ensemble machine learning model, then recommends skincare products "
    "based on ingredient similarity."
)


# =========================
# LOAD MODEL
# =========================

@st.cache_resource
def load_model():
    model = joblib.load("multi_label_hog_model.pkl")
    class_names = joblib.load("class_names.pkl")
    img_size = joblib.load("img_size.pkl")
    return model, class_names, img_size


model, class_names, IMG_SIZE = load_model()



# =========================
# LOAD PRODUCT DATASETS
# =========================

@st.cache_data
def load_products():
    all_products = []

    try:
        korean = pd.read_csv("korean.csv")

        korean = korean.rename(columns={
            "Name": "product_name",
            "Brand": "brand",
            "Label": "product_type",
            "Ingredients": "ingredients",
            "Price": "price"
        })

        korean["origin"] = "Korean"
        all_products.append(korean)

    except Exception as e:
        st.warning(f"korean.csv could not be loaded: {e}")

    try:
        clean = pd.read_csv("skincare_products_clean.csv")

        clean = clean.rename(columns={
            "clean_ingreds": "ingredients"
        })

        if "brand" not in clean.columns:
            clean["brand"] = "Unknown"

        if "origin" not in clean.columns:
            clean["origin"] = "International"

        all_products.append(clean)

    except Exception as e:
        st.warning(f"skincare_products_clean.csv could not be loaded: {e}")

    try:
        skinsort = pd.read_csv("skinsort.csv")

        skinsort = skinsort.rename(columns={
            "name": "product_name",
            "type": "product_type",
            "ingridients": "ingredients"
        })

        if "price" not in skinsort.columns:
            skinsort["price"] = np.nan

        if "country" in skinsort.columns:
            skinsort["origin"] = skinsort["country"]
        else:
            skinsort["origin"] = "International"

        all_products.append(skinsort)

    except Exception as e:
        st.warning(f"skinsort.csv could not be loaded: {e}")

    if len(all_products) == 0:
        st.error("No product datasets could be loaded.")
        return pd.DataFrame()

    products = pd.concat(all_products, ignore_index=True)

    required_columns = [
        "product_name",
        "brand",
        "product_type",
        "ingredients",
        "price",
        "origin"
    ]

    for col in required_columns:
        if col not in products.columns:
            products[col] = "Unknown"

    products = products[required_columns]
    products = products.dropna(subset=["product_name", "ingredients"])

    products["product_name"] = products["product_name"].astype(str)
    products["brand"] = products["brand"].astype(str)
    products["product_type"] = products["product_type"].astype(str).str.lower()
    products["ingredients"] = products["ingredients"].astype(str).str.lower()
    products["origin"] = products["origin"].astype(str)

    return products


products_df = load_products()


# =========================
# CONDITION → INGREDIENT MAP
# =========================

CONDITION_INGREDIENTS = {
    "acne": [
        "salicylic acid",
        "benzoyl peroxide",
        "niacinamide",
        "zinc",
        "tea tree",
        "azelaic acid"
    ],
    "blackheads": [
        "salicylic acid",
        "glycolic acid",
        "lactic acid",
        "retinol",
        "niacinamide"
    ],
    "dark spots": [
        "vitamin c",
        "niacinamide",
        "alpha arbutin",
        "azelaic acid",
        "kojic acid",
        "glycolic acid"
    ],
    "pores": [
        "niacinamide",
        "salicylic acid",
        "zinc",
        "retinol",
        "clay"
    ],
    "wrinkles": [
        "retinol",
        "peptides",
        "hyaluronic acid",
        "vitamin c",
        "ceramide",
        "collagen"
    ]
}

ROUTINE_DEFAULT_INGREDIENTS = {
    "Cleanser": [
        "glycerin",
        "panthenol",
        "ceramide",
        "green tea",
        "aloe",
        "centella"
    ],
    "Treatment / Serum": [
        "niacinamide",
        "hyaluronic acid",
        "panthenol",
        "centella",
        "green tea"
    ],
    "Moisturizer": [
        "glycerin",
        "hyaluronic acid",
        "ceramide",
        "squalane",
        "panthenol",
        "aloe",
        "centella"
    ],
    "Sunscreen": [
        "zinc oxide",
        "titanium dioxide",
        "avobenzone",
        "octocrylene",
        "octinoxate",
        "homosalate",
        "uv filter",
        "spf",
        "sunscreen"
    ]
}

# =========================
# IMAGE PREPROCESSING + HOG
# =========================

def preprocess_skin_image(img):
    img = np.array(img)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    if len(img.shape) == 3 and img.shape[-1] == 4:
        img = img[:, :, :3]

    # Improve lighting / contrast
    img_yuv = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
    img = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)

    return img

def extract_hog_features(img):
    img = preprocess_skin_image(img)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )
    return features.reshape(1, -1)


# =========================
# MODEL PREDICTION & FACE CROP
# =========================

def detect_and_crop_face(image):
    # Convert PIL Image to OpenCV format
    img_cv = np.array(image)
    if len(img_cv.shape) == 3 and img_cv.shape[-1] == 4:
        img_cv = img_cv[:, :, :3]
        
    if len(img_cv.shape) == 3:
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_cv
        
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
    
    if len(faces) == 0:
        return image # Return original if no face found
        
    # Get largest face
    largest_face = max(faces, key=lambda rect: rect[2] * rect[3])
    x, y, w, h = largest_face
    
    # Add 20% padding to capture forehead and chin
    pad_x = int(w * 0.2)
    pad_y = int(h * 0.2)
    
    x_start = max(0, x - pad_x)
    y_start = max(0, y - pad_y)
    x_end = min(img_cv.shape[1], x + w + pad_x)
    y_end = min(img_cv.shape[0], y + h + pad_y)
    
    cropped = img_cv[y_start:y_end, x_start:x_end]
    cropped = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    
    return Image.fromarray(cropped)

def predict_skin_conditions(image, threshold=0.40):
    features = extract_hog_features(image)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        
        predicted_conditions = []
        for i, class_name in enumerate(class_names):
            if probabilities[i] >= threshold:
                predicted_conditions.append((class_name, float(probabilities[i])))
                
        # Sort by confidence
        predicted_conditions.sort(key=lambda x: x[1], reverse=True)
        return predicted_conditions

    # Fallback if no probabilities
    prediction = model.predict(features)[0]
    predicted_conditions = []
    for i, class_name in enumerate(class_names):
        if prediction[i] == 1:
            predicted_conditions.append((class_name, 1.0))
            
    return predicted_conditions


# =========================
# INGREDIENT MATCHING
# =========================

def get_target_ingredients_multiple(conditions):
    all_ingredients = []

    for condition in conditions:
        ingredients = CONDITION_INGREDIENTS.get(condition.lower(), [])
        all_ingredients.extend(ingredients)

    return list(dict.fromkeys(all_ingredients))


def ingredient_match_score(product_ingredients, target_ingredients):
    score = 0
    matched = []

    for ingredient in target_ingredients:
        if ingredient.lower() in product_ingredients:
            score += 1
            matched.append(ingredient)

    return score, matched


# =========================
# KNN RECOMMENDER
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

    knn = NearestNeighbors(
        n_neighbors=min(50, len(products)),
        metric="cosine"
    )

    knn.fit(product_vectors)

    distances, indices = knn.kneighbors(target_vector)

    recommended = products.iloc[indices[0]].copy()
    recommended["knn_distance"] = distances[0]
    recommended["knn_similarity"] = 1 - recommended["knn_distance"]

    return recommended


# =========================
# LINEAR SCORING MODEL
# =========================

def rank_products(products, target_ingredients):
    products = products.copy()

    if len(products) == 0:
        return products

    ingredient_scores = []
    matched_ingredients = []

    for ingredients in products["ingredients"]:
        score, matched = ingredient_match_score(ingredients, target_ingredients)
        ingredient_scores.append(score)
        matched_ingredients.append(", ".join(matched))

    products["ingredient_score"] = ingredient_scores
    products["matched_ingredients"] = matched_ingredients

    if "knn_similarity" not in products.columns:
        products["knn_similarity"] = 0

    products["final_score"] = (
        0.7 * products["ingredient_score"] +
        0.3 * products["knn_similarity"]
    )

    products = products[products["ingredient_score"] > 0]

    products = products.sort_values(
        by="final_score",
        ascending=False
    )

    return products


# =========================
# FILTER BY USER CONSTRAINTS
# =========================

def apply_user_filters(products, origin_preference, max_budget):
    filtered = products.copy()

    if origin_preference == "Korean":
        filtered = filtered[
            filtered["origin"].str.lower().str.contains("korea|korean", na=False)
        ]

    elif origin_preference == "Egyptian":
        filtered = filtered[
            filtered["origin"].str.lower().str.contains("egypt|egyptian", na=False)
        ]

    if max_budget is not None:
        filtered["price_numeric"] = pd.to_numeric(
            filtered["price"],
            errors="coerce"
        )

        filtered = filtered[
            (filtered["price_numeric"].isna()) |
            (filtered["price_numeric"] <= max_budget)
        ]

    return filtered


# =========================
# ROUTINE GENERATION
# =========================

def find_product_by_type(products, keywords):
    if len(products) == 0:
        return None

    for keyword in keywords:
        subset = products[
            products["product_type"].str.contains(keyword, case=False, na=False)
        ]

        if len(subset) > 0:
            return subset.iloc[0]

    return None


def generate_routine(conditions, origin_preference, max_budget):
    condition_ingredients = get_target_ingredients_multiple(conditions)

    filtered_products = apply_user_filters(
        products_df,
        origin_preference,
        max_budget
    )

    routine_steps = {
        "Cleanser": ["cleanser", "wash", "cleansing"],
        "Treatment / Serum": ["serum", "treatment", "toner", "exfoliant"],
        "Moisturizer": ["moisturizer", "moisturiser", "cream", "lotion"],
        "Sunscreen": ["sunscreen", "spf", "sun"]
    }

    routine = {}
    all_ranked_products = []

    for step, type_keywords in routine_steps.items():
        step_ingredients = list(dict.fromkeys(
            condition_ingredients + ROUTINE_DEFAULT_INGREDIENTS.get(step, [])
        ))

        step_products = filtered_products[
            filtered_products["product_type"].str.contains(
                "|".join(type_keywords),
                case=False,
                na=False
            )
        ].copy()

        if len(step_products) == 0:
            step_products = filtered_products.copy()

        knn_products = build_knn_recommender(
            step_products,
            step_ingredients
        )

        ranked_step_products = rank_products(
            knn_products,
            step_ingredients
        )

        if len(ranked_step_products) > 0:
            routine[step] = ranked_step_products.iloc[0]
            all_ranked_products.append(ranked_step_products)
        else:
            routine[step] = None

    if len(all_ranked_products) > 0:
        ranked_products = pd.concat(all_ranked_products, ignore_index=True)
        ranked_products = ranked_products.sort_values(
            by="final_score",
            ascending=False
        )
    else:
        ranked_products = pd.DataFrame()

    target_ingredients = list(dict.fromkeys(
        condition_ingredients +
        ROUTINE_DEFAULT_INGREDIENTS["Cleanser"] +
        ROUTINE_DEFAULT_INGREDIENTS["Treatment / Serum"] +
        ROUTINE_DEFAULT_INGREDIENTS["Moisturizer"] +
        ROUTINE_DEFAULT_INGREDIENTS["Sunscreen"]
    ))

    return routine, ranked_products, target_ingredients


# =========================
# STREAMLIT UI
# =========================

st.header("1. Skin Image Input")

input_method = st.radio(
    "Choose input method:",
    ["Upload Photo", "Open Camera"]
)

image = None

if input_method == "Upload Photo":
    uploaded_file = st.file_uploader(
        "Upload a skin image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)

elif input_method == "Open Camera":
    camera_file = st.camera_input("Take a skin photo")

    if camera_file is not None:
        image = Image.open(camera_file)


if image is not None:
    st.image(image, caption="Input Image", width=300)

    st.header("2. Skin Condition Prediction")

    # --- Face Cropping ---
    cropped_image = detect_and_crop_face(image)
    if cropped_image != image:
        st.image(cropped_image, caption="Cropped to Face (Ignoring Neck/Background)", width=300)
    else:
        st.info("No face detected. Analyzing full image.")

    predicted_conditions = predict_skin_conditions(cropped_image, threshold=0.40)
    
    st.write("### Suggested condition by the model")
    st.info(
        "The model prediction is only a suggestion. "
        "Please confirm it or add any other skin concerns below."
    )

    for condition, prob in predicted_conditions:
        st.write(f"- **{condition}** ({prob:.2f})")

    st.header("3. User Validation")

    st.info(
        "The model may not detect all concerns. "
        "Please select all skin conditions that apply."
    )

    default_conditions = [condition for condition, prob in predicted_conditions]

    confirmed_conditions = st.multiselect(
        "Select one or more skin conditions:",
        class_names,
        default=default_conditions
    )

    if len(confirmed_conditions) == 0:
        st.warning("Please select at least one condition.")
        st.stop()

    st.success(f"Confirmed conditions: {', '.join(confirmed_conditions)}")

    st.header("4. User Preferences")

    origin_preference = st.selectbox(
        "Product origin preference:",
        ["Any", "Korean", "Egyptian"]
    )

    max_budget = st.number_input(
        "Maximum budget (optional)",
        min_value=0.0,
        value=0.0,
        step=10.0
    )

    if max_budget == 0:
        max_budget = None

    if st.button("Generate Routine"):
        routine, ranked_products, target_ingredients = generate_routine(
            confirmed_conditions,
            origin_preference,
            max_budget
        )

        st.header("5. Recommended Ingredients")

        if len(target_ingredients) > 0:
            st.write(", ".join(target_ingredients))
        else:
            st.warning("No ingredient mapping found for the selected conditions.")

        st.header("6. Personalized Routine")

        for step, product in routine.items():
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
                st.warning(f"No suitable product found for {step}.")

        st.header("7. Top Matching Products")

        if len(ranked_products) > 0:
            st.dataframe(
                ranked_products[
                    [
                        "product_name",
                        "brand",
                        "product_type",
                        "origin",
                        "matched_ingredients",
                        "ingredient_score",
                        "knn_similarity",
                        "final_score",
                        "price"
                    ]
                ].head(20)
            )
        else:
            st.warning("No matching products found.")