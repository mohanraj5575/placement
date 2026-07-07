# 🎓 Student Placement Predictor

A Streamlit web app that predicts whether a student is likely to get placed, based on academic performance, internships, projects, and other factors — powered by a trained scikit-learn model.

## 📁 Files needed in this folder

```
├── app.py              → the Streamlit app
├── requirements.txt    → Python dependencies
└── model.pkl           → trained model + scaler + encoders (from your Colab notebook)
```

**Important:** `model.pkl` is NOT included here — you must generate it yourself from your training notebook (see "Generating model.pkl" below) and place it in this same folder.

## 🚀 Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL shown in your terminal (usually `http://localhost:8501`).

## ☁️ Deploy for free — Streamlit Community Cloud

1. Create a GitHub repository and push these 3 files to it (`app.py`, `requirements.txt`, `model.pkl`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repo and branch, set the main file to `app.py`.
4. Click **Deploy** — you'll get a public link you can share with anyone.

## 🧠 Generating model.pkl (from Colab)

At the end of your training notebook, run:

```python
import pickle

artifacts = {
    'model': best_model,
    'scaler': scaler,
    'le_extracurricular': le_extracurricular,
    'le_training': le_training,
    'le_branch': le_branch,
    'le_target': le_target
}

with open('model.pkl', 'wb') as f:
    pickle.dump(artifacts, f)
```

Then download `model.pkl` from the Colab file panel and place it next to `app.py`.

## ✅ Features

- Clean, dark-themed, card-based UI
- Instant placement prediction with confidence score
- Friendly error messages if the model file is missing or corrupted
- Session-based prediction history (view multiple predictions made in one visit)
- Reset button to clear the form

## ⚠️ Disclaimer

This app gives a statistical, probability-based estimate for educational purposes. It is not a guarantee of any real-world placement outcome.
