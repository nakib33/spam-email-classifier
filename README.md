<<<<<<< HEAD
# SpamGuard — Spam Email Classification

Binary **spam / ham** classifier built from the Spam Email Classification project notebook.

- **Features:** TF-IDF (top 3,000 terms)
- **Model:** Logistic Regression (grid-searched `C` + solver)
- **API:** FastAPI
- **UI:** Custom HTML / CSS / JS (not copied from other repos)

Trained on the [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) dataset (~5.5k messages).

## Project layout

```
spam-email-classifier/
├── spam_email_classification.ipynb   # Full EDA + training notebook
├── main.py                           # FastAPI app
├── preprocess.py                     # Shared clean_text() for train + serve
├── templates/index.html              # Web UI
├── static/css/style.css
├── static/js/app.js
├── data/spam.csv                     # Dataset
├── models/spam_classifier.joblib     # Saved model bundle (from notebook)
├── outputs/*.png                     # EDA / eval plots (auto-saved)
└── requirements.txt
```

## Setup

```bash
cd spam-email-classifier
pip install -r requirements.txt
```

## Train (notebook)

Open and run `spam_email_classification.ipynb` top to bottom, **or**:

```bash
jupyter nbconvert --to notebook --execute spam_email_classification.ipynb --inplace
```

What the notebook does:

1. Load & clean `data/spam.csv` (merge overflow columns, drop bad labels/duplicates)
2. EDA plots — **auto-saved** into `outputs/` (no manual image export)
3. Text cleaning: lowercase → strip URLs/digits/punctuation → tokenize → stopwords → lemmatize
4. BoW + TF-IDF feature demos
5. Train / evaluate Logistic Regression, Naive Bayes, class weights, optional SMOTE
6. GridSearchCV on F1 → export `models/spam_classifier.joblib`

Re-running the notebook overwrites plots in `outputs/` automatically.

## Run the API

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

| URL | Description |
|-----|-------------|
| http://localhost:8000 | Web UI |
| http://localhost:8000/docs | Swagger |
| http://localhost:8000/health | Health + model metrics |
| `POST /predict` | Classify one message |
| `GET /examples` | Sample spam / ham texts |
| `GET /metrics` | Training metrics summary |

### Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"message": "Congratulations! You have won a FREE iPhone. Click here to claim your prize."}'
```

### Example response

```json
{
  "label": "SPAM",
  "is_spam": true,
  "probability_spam": 0.9727,
  "probability_ham": 0.0273,
  "confidence_pct": 97.3,
  "cleaned_message": "congratulations free iphone click claim prize",
  "model_name": "Logistic Regression",
  "char_count": 76,
  "word_count": 13
}
```

## Preprocessing (train = serve)

Shared in `preprocess.py`:

1. Lowercase  
2. Remove URLs  
3. Remove digits  
4. Remove punctuation  
5. Tokenize (NLTK)  
6. Drop stopwords & single-character tokens  
7. Lemmatize (verb POS)  

The cleaning function is **not** pickled inside the model file — only the vectorizer + classifier are — so uvicorn reload stays reliable.

## Typical test metrics

After a full notebook run you should see roughly:

| Metric    | ~Value |
|-----------|--------|
| Accuracy  | 0.98   |
| Precision | 0.97   |
| Recall    | 0.87   |
| F1        | 0.92   |
| AUC       | 0.98   |

(Exact numbers can vary slightly by environment / library version.)
=======
# spam-email-classifier
>>>>>>> 8ecab268b9c8334e457090b459d6516df9f8a809
