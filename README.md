# SpamGuard — Spam Email Classification

A binary spam/ham classifier built on the SMS Spam Collection dataset using TF-IDF features and Logistic Regression, served through a FastAPI web application.

## Project Structure

```
spam-email-classifier/
├── data/
│   └── spam.csv                          # SMS Spam Collection dataset
├── models/
│   └── spam_classifier.joblib            # Trained model bundle (vectorizer + model + metadata)
├── outputs/
│   ├── 01_class_distribution.png         # Spam vs ham class distribution
│   ├── 02_message_length_distribution.png
│   ├── 03_message_length_boxplot.png
│   ├── 04_bow_correlation_heatmap.png
│   ├── 05_confusion_matrix.png           # Baseline model confusion matrix
│   ├── 06_roc_curve.png                  # Baseline model ROC curve
│   ├── 07_metrics_summary.png
│   ├── 08_confusion_matrix_tuned.png     # Tuned model confusion matrix
│   └── 09_roc_curve_tuned.png            # Tuned model ROC curve
├── static/
│   ├── css/
│   └── js/
├── templates/
│   └── index.html                        # Web UI template
├── main.py                               # FastAPI application
├── preprocess.py                         # Shared text cleaning utilities
├── spam_email_classification.ipynb       # Training notebook
├── spam.csv                              # Copy of dataset at project root
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset

The project uses the **SMS Spam Collection** dataset (5,572 messages) with two classes: `ham` and `spam`. The raw CSV is encoded in Latin-1 and contains columns `v1` (label) and `v2` (message text), along with overflow columns that are merged back into the message during cleaning.

## Text Preprocessing Pipeline

The `preprocess.py` module provides a shared `clean_text()` function used by both the training notebook and the FastAPI app. Steps:

1. Lowercase
2. Remove URLs
3. Remove digits
4. Remove punctuation
5. Tokenize (NLTK `word_tokenize`)
6. Remove stopwords and single-character tokens
7. Lemmatize (verb POS via WordNetLemmatizer)
8. Re-join tokens

## Training

The full training workflow is in `spam_email_classification.ipynb`:

- Data loading and cleaning
- Exploratory data analysis (class distribution, message length, bag-of-words correlation)
- Text preprocessing using the shared pipeline
- Feature extraction with CountVectorizer and TfidfVectorizer
- Baseline models: Logistic Regression and Multinomial Naive Bayes
- Hyperparameter tuning via GridSearchCV with StratifiedKFold cross-validation
- Evaluation metrics: accuracy, precision, recall, F1, AUC
- All plots auto-save to `outputs/`
- Final model bundle (vectorizer, model, metadata) exported to `models/spam_classifier.joblib`

## API Endpoints

The FastAPI application (`main.py`) loads the trained model bundle at startup and exposes the following endpoints:

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Web UI (renders `index.html` with model metadata) |
| GET | `/health` | Health check and model status |
| POST | `/predict` | Classify a message as spam or ham |
| GET | `/examples` | Sample spam and ham messages |
| GET | `/metrics` | Model performance metrics and preprocessing details |

### Predict Request

```json
{
  "message": "Congratulations! You have won a FREE iPhone. Click here to claim."
}
```

### Predict Response

```json
{
  "label": "SPAM",
  "is_spam": true,
  "probability_spam": 0.9632,
  "probability_ham": 0.0368,
  "confidence_pct": 96.3,
  "cleaned_message": "congratulations win free iphone click claim",
  "model_name": "Logistic Regression",
  "char_count": 64,
  "word_count": 10
}
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/nakib33/spam-email-classifier.git
cd spam-email-classifier
```

2. Create a virtual environment and install dependencies:

```bash
python -m venv venv
source venv/bin/activate   # Linux/macOS
venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

3. Train the model (if not using the pre-saved bundle):

   Run the `spam_email_classification.ipynb` notebook. This saves the model bundle to `models/spam_classifier.joblib`.

## Usage

Start the FastAPI server:

```bash
python main.py
```

The server runs on `http://0.0.0.0:8000` with auto-reload enabled.

Alternatively, with uvicorn directly:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://localhost:8000` in a browser to access the web UI, or interact with the API directly.

## Dependencies

```
fastapi>=0.110.0
uvicorn[standard]>=0.27.0
scikit-learn>=1.4.0
pandas>=2.0.0
numpy>=1.26.0
joblib>=1.3.0
nltk>=3.8.0
matplotlib>=3.8.0
seaborn>=0.13.0
imbalanced-learn>=0.12.0
python-multipart>=0.0.9
jupyter>=1.0.0
nbconvert>=7.0.0
ipykernel>=6.0.0
```

## Author

Nakib Uddin Ahmed ([nakib33](https://github.com/nakib33))


