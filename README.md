# NLP Support Ticket Classifier

**Shruti Sanjay Patil** | Data Analyst and Data Engineer

A five-class text classification project that routes customer support
tickets to the right team automatically: **billing**, **technical**,
**account**, **delivery** or **feedback**. It builds on my academic NLP
work in multi-class text classification and harmful-content detection,
applied here to a practical support-triage problem.

## Problem

Support teams lose time reading and manually routing every incoming
ticket. A lightweight classifier that reads the ticket text and predicts
the category can send each ticket to the right queue straight away, and
flag the ones it is unsure about for a human to check. This project
builds that classifier from scratch and measures how well it works.

## Data: synthetic, clearly labelled

All data in this project is **synthetic**. Tickets are generated from
templates written in `src/data.py`, with a deterministic seed (42), so
anyone can regenerate exactly the same dataset. No real customer data,
real tickets or personal information are used anywhere.

To keep the task honest rather than trivially easy, the generator adds:

- Ambiguous templates whose wording overlaps another category, labelled
  by their main intent, as a human triage agent would read them.
- Mixed-intent tickets: with probability 0.18, a ticket also contains a
  second request from a different category, while the label stays with
  the primary request.
- Word dropout: each word is dropped with probability 0.18, mimicking
  short, messy real messages.

The dataset contains 1000 tickets, balanced across the five classes,
split into 800 training tickets and 200 test tickets using a stratified
split, so every class has the same share in train and test.

## Method

1. **Text preprocessing** (`src/model.py`): lowercase the text, extract
   word tokens, remove a small stopword list, and apply a simple suffix
   stemmer so related word forms share a token.
2. **Vocabulary**: built from the training tickets only, keeping tokens
   that appear in at least 2 training documents (`min_df`), giving a
   vocabulary of 316 tokens. Building the vocabulary on training data
   only avoids leaking test information into the model.
3. **Classifier**: Multinomial Naive Bayes implemented directly with
   numpy, with no scikit-learn. Word counts per class are turned into
   Laplace-smoothed word likelihoods (alpha = 1.0), combined with class
   priors, and predictions are made in log space for numerical
   stability. Writing it by hand makes every step of the maths visible
   and checkable.
4. **Evaluation**: accuracy, macro F1, per-class precision, recall and
   F1, and a full confusion matrix, all computed on the held-out test
   set and saved to `outputs/results.json` and
   `outputs/confusion_matrix.csv`.

## Results

Verified results from `outputs/results.json`, produced by running the
pipeline in this repository:

- **Accuracy: 0.895**
- **Macro F1: 0.8954**
- Test set: 200 tickets, 40 per class

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| billing | 0.9744 | 0.95 | 0.962 | 40 |
| technical | 0.875 | 0.875 | 0.875 | 40 |
| account | 0.8947 | 0.85 | 0.8718 | 40 |
| delivery | 0.8222 | 0.925 | 0.8706 | 40 |
| feedback | 0.9211 | 0.875 | 0.8974 | 40 |

Confusion matrix, rows are the true label and columns are the predicted
label, in the order billing, technical, account, delivery, feedback:

| True \ Predicted | billing | technical | account | delivery | feedback |
|---|---|---|---|---|---|
| billing | 38 | 1 | 1 | 0 | 0 |
| technical | 0 | 35 | 2 | 2 | 1 |
| account | 1 | 2 | 34 | 3 | 0 |
| delivery | 0 | 0 | 1 | 37 | 2 |
| feedback | 0 | 2 | 0 | 3 | 35 |

Billing is the easiest class to identify, with the highest precision and
recall. Most errors sit between account, technical and delivery, which
matches the mixed-intent and ambiguous tickets in the data: a message
that mainly asks about account access but also mentions a late parcel is
genuinely hard to route to a single queue.

## How to run

Requires Python 3 and numpy. From the project root:

```bash
pip install -r requirements.txt
python3 -m src.pipeline
python3 -m unittest discover -s tests -v
```

The pipeline regenerates the synthetic data, trains the classifier,
evaluates it on the test set, and rewrites `outputs/results.json` and
`outputs/confusion_matrix.csv`. Because the seed is fixed, the results
are identical on every run.

## Project structure

```text
nlp-support-ticket-classifier/
  README.md
  requirements.txt
  src/
    data.py       synthetic ticket generation and stratified split
    model.py      preprocessing, Naive Bayes, evaluation metrics
    pipeline.py   end-to-end run, writes the outputs
  outputs/
    results.json          verified metrics from the pipeline run
    confusion_matrix.csv  confusion matrix in CSV form
  tests/
    test_classifier.py    unit tests for data, model and metrics
```

## Limits and next steps

- The data is synthetic and template-based, so these scores show the
  method works on controlled text, not that it would score the same on
  real tickets. Real data would bring typos, slang, multiple languages
  and categories that drift over time.
- Mixed-intent tickets are forced into a single label. A multi-label
  version, predicting every relevant category, would match real support
  work better.
- Naive Bayes treats every word independently and ignores word order.
  Natural next steps are TF-IDF features with logistic regression, then
  a transformer-based classifier, compared on the same test split.
- There is no confidence threshold yet. In production, low-confidence
  predictions should go to a human instead of being auto-routed.

## Contact

Shruti Sanjay Patil, shrutisanjay203@gmail.com,
[linkedin.com/in/shrutisp03](https://www.linkedin.com/in/shrutisp03).
Open to relocation across the UK.
