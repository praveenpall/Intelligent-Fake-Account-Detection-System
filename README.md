# Intelligent Fake Account Detection System

A machine learning web app that detects **fake Instagram accounts** from profile metadata using a **Random Forest classifier**, with an interactive [Streamlit](https://streamlit.io/) interface.

## Features

- Upload a CSV of account profiles and classify each as **Fake** or **Genuine**
- Summary of total, fake and genuine accounts with percentages
- Per-account prediction table, downloadable as CSV
- Accuracy score and chart when the uploaded CSV includes a `fake` label column

## Tech Stack

Python · Streamlit · scikit-learn (RandomForestClassifier) · pandas · NumPy · Matplotlib · joblib

## Project Structure

```
.
├── app/
│   └── app.py              # Streamlit application (entry point)
├── data/
│   ├── train.csv           # Training dataset (576 accounts)
│   └── test.csv            # Test dataset (120 accounts)
├── model/
│   └── fraud_model.joblib  # Trained Random Forest model
├── notebooks/
│   └── home.ipynb          # Data exploration, training and evaluation
├── requirements.txt
└── README.md
```

## Dataset Features

| Feature | Description |
|---|---|
| `profile pic` | Has a profile picture (1/0) |
| `nums/length username` | Ratio of digits in username |
| `fullname words` | Number of words in full name |
| `nums/length fullname` | Ratio of digits in full name |
| `name==username` | Full name equals username (1/0) |
| `description length` | Length of bio |
| `external URL` | Bio contains an external URL (1/0) |
| `private` | Account is private (1/0) |
| `#posts` | Number of posts |
| `#followers` | Number of followers |
| `#follows` | Number of accounts followed |
| `fake` | Target label: 1 = fake, 0 = genuine |

## Model

A `RandomForestClassifier` (100 trees) trained on an 80/20 split of `data/train.csv`, reaching about **89.7% accuracy** on the held-out split (see the notebook).

## Installation

```bash
git clone https://github.com/praveenpall/Intelligent-Fake-Account-Detection-System.git
cd Intelligent-Fake-Account-Detection-System
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> The bundled model was saved with scikit-learn 1.8.0; use the same version (or retrain via the notebook) to avoid compatibility warnings.

## Usage

Run from the repository root (the app loads `model/fraud_model.joblib` by relative path):

```bash
streamlit run app/app.py
```

Then upload `data/test.csv` (or any CSV with the columns above) and click **Run Random Forest Classifier**.

## Retraining

Open `notebooks/home.ipynb` and run all cells from the `notebooks/` directory; it rewrites `model/fraud_model.joblib`.
