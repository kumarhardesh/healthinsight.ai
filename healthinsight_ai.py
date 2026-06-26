
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import re
import string

# NLTK
import nltk
nltk.download("stopwords",      quiet=True)
nltk.download("punkt",          quiet=True)
nltk.download("punkt_tab",      quiet=True)
nltk.download("wordnet",        quiet=True)
nltk.download("averaged_perceptron_tagger", quiet=True)

from nltk.corpus   import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem     import WordNetLemmatizer

# Sklearn
from sklearn.model_selection  import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model     import LogisticRegression
from sklearn.naive_bayes      import MultinomialNB
from sklearn.svm              import LinearSVC
from sklearn.metrics          import (accuracy_score, precision_score,
                                       recall_score, f1_score,
                                       classification_report, confusion_matrix)
from sklearn.pipeline         import Pipeline

# WordCloud
from wordcloud import WordCloud

print("=" * 65)
print("  HealthInsight AI – Healthcare NLP & Sentiment Analysis")
print("=" * 65)



# 1. DATASET  (custom balanced healthcare dataset)
# We create a realistic synthetic dataset of 300 patient reviews.
# In a real project, replace this with a CSV load such as:
#   df = pd.read_csv("healthcare_reviews.csv")

positive_reviews = [
    "The doctors were extremely professional and caring throughout my stay.",
    "Excellent treatment and the nursing staff was very supportive.",
    "I recovered faster than expected thanks to the wonderful medical team.",
    "The hospital was clean, hygienic, and the food was surprisingly good.",
    "My surgeon explained every step clearly; I felt safe and well cared for.",
    "Outstanding care from the emergency department; they saved my life.",
    "The physiotherapy sessions were very effective and the staff was friendly.",
    "Best hospital experience I have ever had. Highly recommend this facility.",
    "Nurses responded quickly to every call and were incredibly compassionate.",
    "The paediatrician was gentle with my child and put our family at ease.",
    "Appointment scheduling was smooth and wait times were minimal.",
    "Very thorough diagnosis; the doctor left no stone unturned.",
    "The pharmacy staff were helpful in explaining my medication dosage.",
    "Discharge process was well organised and the follow-up care was excellent.",
    "Radiology team was professional and quick; results came same day.",
    "I felt genuinely heard by the consultant during my consultation.",
    "The ICU nurses worked tirelessly and kept my family informed every hour.",
    "Great experience overall; the facility is modern and well-equipped.",
    "The specialist took time to answer all my questions thoroughly.",
    "Highly satisfied with the post-operative care and pain management.",
    "Clean environment, respectful staff, and efficient service.",
    "The doctors collaborated well; interdisciplinary care was impressive.",
    "My diabetes management plan from this clinic has transformed my health.",
    "Lab results were accurate and delivered promptly.",
    "The dietitian provided a personalised nutrition plan that actually works.",
    "Rehabilitation programme after my knee surgery was top-notch.",
    "The mental health counsellor was empathetic and non-judgmental.",
    "Appointment reminders via SMS were very convenient.",
    "Cardiac team handled my stent procedure with great skill and care.",
    "Staff treated every patient with dignity regardless of background.",
    "The neonatal unit staff were angels during the toughest days of our lives.",
    "My oncologist was honest, compassionate, and incredibly knowledgeable.",
    "The wound-care nurse was meticulous and my incision healed perfectly.",
    "Reception staff greeted us warmly and directed us with clear instructions.",
    "The hospital app made tracking my appointments effortless.",
    "Anesthesia team kept me completely comfortable during the procedure.",
    "The dietitian and physiotherapist worked in tandem – brilliant teamwork.",
    "Painkillers were prescribed correctly and side-effects were minimal.",
    "Friendly and bilingual staff made my elderly parent feel comfortable.",
    "Child-friendly environment in the paediatric ward; kids felt safe.",
    "The cardiologist's explanation of my ECG results was crystal clear.",
    "Nurses maintained strict infection-control protocols throughout.",
    "Emergency response time was incredibly fast; true professionals.",
    "The counselling service helped me cope with my diagnosis positively.",
    "Very impressed by the hospital's commitment to patient education.",
    "Telemedicine consultation was convenient and equally effective.",
    "My allergy history was carefully noted before any medication was given.",
    "The surgeon's skill is evident; minimal scarring after the operation.",
    "Smooth admission process; paperwork was handled efficiently.",
    "Would absolutely return and recommend to friends and family.",
]

negative_reviews = [
    "Waited over four hours in the emergency room without any update.",
    "The nurses were rude and dismissive of my concerns.",
    "My discharge papers had errors and nobody corrected them despite repeated requests.",
    "Billing department overcharged me and the dispute process was a nightmare.",
    "The room was dirty and the bed linen was not changed for three days.",
    "Doctor spent less than two minutes with me and barely listened.",
    "No wheelchair available when my elderly mother was discharged.",
    "Medication was administered at the wrong time multiple times.",
    "The cafeteria food was cold, tasteless, and unhealthy.",
    "Air conditioning in the ward was broken and nobody bothered to fix it.",
    "I had to repeat my medical history to every single department separately.",
    "The lab lost my blood sample and I had to give it again.",
    "Long queues at the pharmacy and staff seemed disorganised.",
    "My surgery was postponed three times without a proper explanation.",
    "Parking facilities are grossly inadequate and extremely expensive.",
    "Communication between departments was terrible; I fell through the cracks.",
    "Nurses call-bell was ignored for over 40 minutes during the night.",
    "No interpreter available even though I had requested one in advance.",
    "The consultant was condescending and did not respect my opinion.",
    "Discharge was rushed without proper instructions for home care.",
    "I was left on a trolley in the corridor for six hours.",
    "My allergies were not flagged and I was given a medication I reacted to.",
    "The X-ray report was delayed by four days causing unnecessary anxiety.",
    "Night shift nurses were inattentive and I had to manage pain alone.",
    "Hospital acquired a secondary infection due to poor hygiene protocols.",
    "Follow-up appointment cancelled last minute via a generic automated message.",
    "Administration staff provided incorrect insurance information.",
    "The mental health unit felt understaffed and patients were neglected.",
    "Post-surgery physiotherapy was completely inadequate.",
    "Billing was completely opaque; hidden charges appeared without explanation.",
    "Doctor prescribed medication without explaining potential side effects.",
    "The ward was overcrowded and privacy was non-existent.",
    "My specialist referral was lost and I waited two extra months.",
    "No paediatric specialist available during the night shift.",
    "The IV drip was not monitored; the site was swollen for hours.",
    "The hospital website appointment system kept crashing.",
    "MRI machine was out of service for an entire week.",
    "Staff refused to address my pain complaints; told me to 'tough it out'.",
    "No follow-up call after a major surgical procedure.",
    "The discharge lounge was chaotic and my taxi was never arranged.",
    "Night nurse did not check on patients for almost three hours.",
    "My personal belongings went missing from the bedside locker.",
    "The physiotherapy team cancelled sessions without prior notice.",
    "Doctor's handwriting on the prescription was illegible leading to errors.",
    "Patient rights were not explained at any point during my stay.",
    "I was charged for consultations that never happened.",
    "The hospital room smelled strongly of disinfectant mixed with urine.",
    "No empathy from staff when I received a serious diagnosis.",
    "Emergency triage nurse was dismissive about my chest pain symptoms.",
    "Patient feedback forms are collected but clearly never acted upon.",
]

neutral_reviews = [
    "The hospital is centrally located and easy to reach by public transport.",
    "Waiting times are average; nothing exceptional but not terrible either.",
    "The ward was adequately staffed during my three-day stay.",
    "Received standard post-operative care as expected for this procedure.",
    "The cafeteria offers a reasonable variety of meals at moderate prices.",
    "Visiting hours are the same as most other hospitals in the city.",
    "The consultation was brief but covered the main points of my condition.",
    "The facility is older but functional; equipment appeared serviceable.",
    "Nursing staff were professional though not particularly warm.",
    "My appointment ran about 20 minutes late, which is fairly common.",
    "The discharge paperwork was standard and took about half an hour.",
    "Lab results came back within the timeframe they initially specified.",
    "The hospital uses an electronic records system like most modern facilities.",
    "Car parking is available on-site at the standard hourly rate.",
    "The ward had shared bathrooms which is typical for this type of facility.",
    "My GP referral was processed within the normal waiting period.",
    "The physiotherapy exercises given were routine for my type of injury.",
    "The surgeon was professional and the procedure went as planned.",
    "Medication was dispensed accurately though I waited the usual time.",
    "The hospital's visiting policy is straightforward and clearly displayed.",
    "The admission process involved the usual identification and insurance checks.",
    "The specialist confirmed the diagnosis my GP had already suspected.",
    "Recovery from the procedure is progressing at the expected rate.",
    "The ward temperature was a bit cool but I was provided extra blankets on request.",
    "Communication was adequate though there is room for improvement.",
    "The nurse gave standard post-discharge instructions verbally and in writing.",
    "The hospital accepts all major insurance providers as listed on their website.",
    "I was informed of the risks before signing the consent form.",
    "The building is undergoing renovation; some inconvenience from noise.",
    "The telemedicine option was available but I chose to attend in person.",
    "Blood pressure monitoring was done at regular intervals as per protocol.",
    "The specialist's waiting room had several other patients ahead of me.",
    "My treatment plan follows the standard national clinical guidelines.",
    "I received a standard patient information booklet at admission.",
    "The hospital's accreditation certificates were displayed in the lobby.",
    "Nurse handover between shifts followed the standard protocol.",
    "The imaging department operates Monday to Friday during regular hours.",
    "Patient meals are timed according to the hospital's standard schedule.",
    "The pharmacy is located on the ground floor near the main exit.",
    "My case was handled by a team of three doctors, which is typical here.",
    "The hospital has a standard no-smoking policy across all its premises.",
    "Follow-up appointment was scheduled for the usual four-week interval.",
    "The medical report I requested was ready within the standard five working days.",
    "The hospital chaplain visited the ward once during my stay.",
    "The diagnostic equipment appeared to be in regular working condition.",
    "Insurance pre-authorisation was required as per standard procedure.",
    "The anaesthesiologist met me briefly before the procedure, as is routine.",
    "Discharge summary was sent to my GP in the usual electronic format.",
    "The outpatient clinic runs on a first-come first-served basis.",
    "My wristband was checked before every procedure, in line with protocol.",
]

reviews  = positive_reviews + negative_reviews + neutral_reviews
labels   = (["positive"] * len(positive_reviews) +
            ["negative"] * len(negative_reviews) +
            ["neutral"]  * len(neutral_reviews))

df = pd.DataFrame({"review": reviews, "sentiment": labels})
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\n[1] Dataset loaded  ➜  {len(df)} samples")
print(df["sentiment"].value_counts().to_string())
print("\nDataset Preview (first 5 rows):")
print(df.head().to_string(index=False))



# 2. TEXT PREPROCESSING
stop_words  = set(stopwords.words("english"))
lemmatizer  = WordNetLemmatizer()

def preprocess(text: str) -> str:
    """Full NLP preprocessing pipeline."""
    # a) Lowercase
    text = text.lower()
    # b) Remove URLs, digits, punctuation
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    # c) Tokenize
    tokens = word_tokenize(text)
    # d) Stopword removal + lemmatization
    tokens = [lemmatizer.lemmatize(t) for t in tokens
              if t not in stop_words and len(t) > 2]
    return " ".join(tokens)

df["clean_review"] = df["review"].apply(preprocess)
print("\n[2] Preprocessing done. Sample cleaned review:")
print("  ORIGINAL:", df["review"].iloc[0])
print("  CLEANED :", df["clean_review"].iloc[0])


# 3. FEATURE EXTRACTION
# – TF-IDF
X = df["clean_review"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

bow   = CountVectorizer(max_features=3000)
X_train_bow = bow.fit_transform(X_train)
X_test_bow  = bow.transform(X_test)

print(f"\n[3] Feature extraction done.")
print(f"    TF-IDF matrix : {X_train_tfidf.shape}")
print(f"    BoW matrix    : {X_train_bow.shape}")


# 4. MODEL TRAINING & EVALUATION

def evaluate(name, model, X_tr, X_te, y_tr, y_te):
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    acc  = accuracy_score(y_te, pred)
    prec = precision_score(y_te, pred, average="weighted", zero_division=0)
    rec  = recall_score(y_te, pred,    average="weighted", zero_division=0)
    f1   = f1_score(y_te, pred,        average="weighted", zero_division=0)
    return {"Model": name, "Accuracy": round(acc,4),
            "Precision": round(prec,4), "Recall": round(rec,4),
            "F1 Score": round(f1,4),
            "predictions": pred, "model_obj": model}

results = []
models_info = [
    ("Logistic Regression (TF-IDF)", LogisticRegression(max_iter=500, C=1.0, random_state=42),
     X_train_tfidf, X_test_tfidf),
    ("Naïve Bayes (TF-IDF)",         MultinomialNB(alpha=0.5),
     X_train_tfidf, X_test_tfidf),
    ("SVM / LinearSVC (TF-IDF)",     LinearSVC(C=1.0, max_iter=1000, random_state=42),
     X_train_tfidf, X_test_tfidf),
    ("Logistic Regression (BoW)",    LogisticRegression(max_iter=500, C=1.0, random_state=42),
     X_train_bow, X_test_bow),
    ("Naïve Bayes (BoW)",            MultinomialNB(alpha=0.5),
     X_train_bow, X_test_bow),
]

print("\n[4] Model Training & Evaluation")
print("-" * 65)
for name, mdl, Xtr, Xte in models_info:
    r = evaluate(name, mdl, Xtr, Xte, y_train, y_test)
    results.append(r)
    print(f"  {name:<38} Acc={r['Accuracy']:.4f}  F1={r['F1 Score']:.4f}")

results_df = pd.DataFrame([{k: v for k, v in r.items()
                             if k not in ("predictions", "model_obj")}
                            for r in results])
print("\nComparison Table:")
print(results_df.to_string(index=False))


# 5. VISUALISATIONS  (saved as PNG files)
plt.style.use("seaborn-v0_8-whitegrid")
COLORS = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#3498db"}

# ── 5a. Sentiment Distribution 
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sentiment_counts = df["sentiment"].value_counts()

axes[0].bar(sentiment_counts.index,
            sentiment_counts.values,
            color=[COLORS[s] for s in sentiment_counts.index],
            edgecolor="white", linewidth=1.2)
axes[0].set_title("Sentiment Distribution (Bar Chart)", fontsize=14, fontweight="bold")
axes[0].set_xlabel("Sentiment Class"); axes[0].set_ylabel("Count")
for i, (s, v) in enumerate(zip(sentiment_counts.index, sentiment_counts.values)):
    axes[0].text(i, v + 1, str(v), ha="center", fontweight="bold")

axes[1].pie(sentiment_counts.values,
            labels=sentiment_counts.index,
            colors=[COLORS[s] for s in sentiment_counts.index],
            autopct="%1.1f%%", startangle=140,
            wedgeprops=dict(edgecolor="white", linewidth=1.5))
axes[1].set_title("Sentiment Distribution (Pie Chart)", fontsize=14, fontweight="bold")

plt.tight_layout()
plt.savefig("sentiment_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[5a] Saved: sentiment_distribution.png")

#  5b. Word Clouds
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, sentiment in zip(axes, ["positive", "negative", "neutral"]):
    corpus = " ".join(df[df["sentiment"] == sentiment]["clean_review"])
    wc = WordCloud(width=600, height=400,
                   background_color="white",
                   colormap="RdYlGn" if sentiment == "positive" else
                            "Reds"   if sentiment == "negative" else "Blues",
                   max_words=80, prefer_horizontal=0.9).generate(corpus)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(f"{sentiment.capitalize()} Reviews – Word Cloud",
                 fontsize=13, fontweight="bold", color=COLORS[sentiment])

plt.tight_layout()
plt.savefig("wordclouds.png", dpi=150, bbox_inches="tight")
plt.close()
print("[5b] Saved: wordclouds.png")

#  5c. Confusion Matrices (top 3 TF-IDF models) 
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
label_names = ["negative", "neutral", "positive"]
tfidf_models = [r for r in results if "TF-IDF" in r["Model"]]

for ax, r in zip(axes, tfidf_models):
    cm = confusion_matrix(y_test, r["predictions"], labels=label_names)
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrRd",
                xticklabels=label_names, yticklabels=label_names,
                linewidths=0.5, ax=ax, cbar=False)
    ax.set_title(r["Model"].replace(" (TF-IDF)", ""),
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

plt.suptitle("Confusion Matrices – TF-IDF Models", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()
print("[5c] Saved: confusion_matrices.png")

#  5d. Model Comparison Bar Chart 
metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
x = np.arange(len(results_df))
width = 0.2

fig, ax = plt.subplots(figsize=(14, 6))
for i, metric in enumerate(metrics):
    ax.bar(x + i * width, results_df[metric],
           width=width, label=metric, edgecolor="white")

ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(results_df["Model"], rotation=20, ha="right", fontsize=9)
ax.set_ylim(0, 1.15)
ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
ax.set_ylabel("Score")
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("[5d] Saved: model_comparison.png")

#  5e. Top TF-IDF Features 
# Best model = Logistic Regression TF-IDF
lr_model = results[0]["model_obj"]          # LR TF-IDF is index 0
classes   = lr_model.classes_
feature_names = np.array(tfidf.get_feature_names_out())

fig, axes = plt.subplots(1, 3, figsize=(17, 6))
for ax, cls in zip(axes, ["negative", "neutral", "positive"]):
    idx   = list(classes).index(cls)
    coef  = lr_model.coef_[idx]
    top_n = 15
    top_idx  = np.argsort(coef)[-top_n:][::-1]
    top_feat = feature_names[top_idx]
    top_val  = coef[top_idx]
    ax.barh(top_feat[::-1], top_val[::-1], color=COLORS[cls], edgecolor="white")
    ax.set_title(f"Top Features – {cls.capitalize()}", fontweight="bold")
    ax.set_xlabel("TF-IDF Coefficient")

plt.suptitle("Top 15 Discriminative Features per Sentiment Class", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("top_features.png", dpi=150, bbox_inches="tight")
plt.close()
print("[5e] Saved: top_features.png")



# 6. DETAILED CLASSIFICATION REPORT (best model)

best     = max(results, key=lambda r: r["F1 Score"])
best_mdl = best["model_obj"]
best_Xte = X_test_tfidf if "TF-IDF" in best["Model"] else X_test_bow
# Correct vectorizer for sample predictions
best_vec = tfidf if "TF-IDF" in best["Model"] else bow

print("\n[6] Best Model:", best["Model"])
print(classification_report(y_test, best["predictions"],
                             target_names=["negative", "neutral", "positive"]))


# 7. SAMPLE PREDICTIONS

sample_texts = [
    "The doctors and nurses were absolutely wonderful. I felt very well cared for.",
    "I waited for hours and nobody told me anything. Very disappointed.",
    "The hospital is in a convenient location near the city centre.",
    "Terrible experience. The staff ignored my pain for hours.",
    "Very professional team. My surgery went perfectly and recovery was smooth.",
]

print("\n[7] Sample Predictions (Best Model)")
print("-" * 65)
for text in sample_texts:
    cleaned = preprocess(text)
    vec     = best_vec.transform([cleaned])
    pred    = best_mdl.predict(vec)[0]
    emoji   = "✅" if pred == "positive" else "❌" if pred == "negative" else "➖"
    print(f"  {emoji} [{pred.upper():>8}]  {text[:70]}")



# 8. FLOWCHART (text-based summary)

print("""
[8] NLP PIPELINE FLOWCHART
  [Data Collection]
       │  (Patient reviews – custom balanced 150-sample dataset)
       ▼
  [Text Preprocessing]
       │  lowercase → remove URLs/digits/punctuation
       ▼
  [Tokenization]
       │  word_tokenize (NLTK)
       ▼
  [Stopword Removal]
       │  NLTK English stopwords
       ▼
  [Lemmatization]
       │  WordNetLemmatizer
       ▼
  [Feature Extraction]
       │  TF-IDF (1-gram + 2-gram, max 3000 features)
       │  BoW (CountVectorizer, max 3000 features)
       ▼
  [Model Training]
       │  Logistic Regression | Naïve Bayes | LinearSVC
       ▼
  [Sentiment Classification]
       │  positive / negative / neutral
       ▼
  [Performance Evaluation]
       │  Accuracy | Precision | Recall | F1-Score | Confusion Matrix
       ▼
  [Result Visualisation]
       └─ Sentiment Distribution | Word Clouds | Confusion Matrices
          Model Comparison | Top Features
══════════════════════════════════════════════════════════════════
""")

print("=" * 65)
print("  All tasks completed successfully!")
print("  Output files generated:")
print("    • sentiment_distribution.png")
print("    • wordclouds.png")
print("    • confusion_matrices.png")
print("    • model_comparison.png")
print("    • top_features.png")
print("=" * 65)