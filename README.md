# Syntecxhub_Sentiment_Analysis_Tool

**Syntecxhub AI Internship – Project 2: Sentiment Analysis Tool**
Author: Fawad Khan

A Python machine-learning tool that classifies text (reviews / tweets) as **positive** or **negative**. It loads labeled data, cleans and tokenizes the text, converts it to numeric features, trains a classifier, evaluates it, and offers a small command-line interface for predicting new text.

![Results](sentiment_results.png)

## Features
- Loads labeled data from a CSV (`text`, `label` columns)
- **Preprocessing:** lower-casing, removal of URLs, @mentions, HTML and digits, tokenization, stop-word removal
- **Negation handling:** "not good" becomes `NOT_good`, so the model understands it is negative
- **Features:** CountVectorizer or TF-IDF (with unigrams + bigrams)
- **Classifiers:** Naive Bayes or Logistic Regression
- **Evaluation:** accuracy, precision, recall, macro F1, confusion matrix
- `compare` command that tests all 4 combinations side by side
- Shows the most positive / negative words the model learned
- CLI: one-off prediction or interactive chat mode, with confidence score
- Unit tests

## Project structure
```
Syntecxhub_Sentiment_Analysis_Tool/
├── sentiment_tool.py        # preprocessing, features, training, evaluation, CLI
├── test_sentiment_tool.py   # unit tests
├── reviews.csv              # sample labeled dataset (800 reviews)
├── sentiment_results.png    # results chart
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation
```bash
git clone https://github.com/FawadKhan-art/Syntecxhub_Sentiment_Analysis_Tool.git
cd Syntecxhub_Sentiment_Analysis_Tool
pip install -r requirements.txt
```
Requires Python 3.8+.

## Usage
```bash
python sentiment_tool.py compare                        # compare all 4 model combinations
python sentiment_tool.py train                          # train, evaluate and save the model
python sentiment_tool.py predict "I loved this movie"   # single prediction
python sentiment_tool.py chat                           # interactive mode (default)
```
Options: `--data FILE.csv`, `--vectorizer {tfidf,count}`, `--model {lr,nb}`, `--model-path FILE`.

If no saved model exists, the tool trains one automatically the first time.

### Example CLI session
```
=== Sentiment Analysis Tool ===
Your text > I loved this movie, absolutely fantastic!
  Sentiment: POSITIVE 😊   (confidence 93.4%)
Your text > The food was not good at all
  Sentiment: NEGATIVE 😞   (confidence 87.7%)
Your text > Not bad, I would go again
  Sentiment: POSITIVE 😊   (confidence 92.2%)
Your text > Terrible service and rude staff
  Sentiment: NEGATIVE 😞   (confidence 78.9%)
```

## Results (sample dataset, 80/20 stratified split)
| Model | Accuracy | Macro F1 |
|---|---|---|
| CountVectorizer + Naive Bayes | 0.969 | 0.969 |
| CountVectorizer + Logistic Regression | 0.969 | 0.969 |
| TF-IDF + Naive Bayes | 0.969 | 0.969 |
| TF-IDF + Logistic Regression | 0.963 | 0.962 |

> **Note:** `reviews.csv` is a small sample dataset (800 balanced reviews, written from templates and hand-written sentences) included so the project runs out of the box. Because the sentences are repetitive, these scores are **higher than you would get on real-world data**. For realistic results, train on a public dataset such as the IMDB movie reviews, Amazon reviews or Sentiment140 tweets:
> ```bash
> python sentiment_tool.py --data my_dataset.csv train
> ```
> Your CSV needs a `text` column and a `label` column (`positive`/`negative` or `1`/`0`).

## How it works
1. **Load** the CSV and normalise the labels.
2. **Clean + tokenize** each text (`clean_text`, `tokenize`).
3. **Vectorize** the tokens into numbers: CountVectorizer counts words; TF-IDF down-weights very common words.
4. **Train** Naive Bayes or Logistic Regression on 80% of the data.
5. **Evaluate** on the unseen 20%: accuracy, F1, confusion matrix.
6. **Predict** new text through the CLI, with a confidence score.

## Run the tests
```bash
python -m unittest -v
```

## Ideas for improvement
- Train on a large real dataset (IMDB, Sentiment140)
- Add a neutral class
- Try SVM or a transformer model

---
*Built during the Syntecxhub AI Internship. #Syntecxhub*
