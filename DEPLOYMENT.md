# Deployment Guide — Streamlit Cloud

Deploy your Spam Email Detection app publicly for free using Streamlit Community Cloud.

## Prerequisites

1. **GitHub account** — https://github.com/
2. **Streamlit Cloud account** — https://share.streamlit.io/ (sign in with GitHub)

---

## Step 1: Push Code to GitHub

### 1.1 Create a GitHub Repository

1. Go to https://github.com/new
2. Repository name: `spam-email-detection` (or your preferred name)
3. Choose **Public** (required for free Streamlit Cloud tier)
4. Do **NOT** check "Add a README file" (we already have one)
5. Click **"Create repository"**

### 1.2 Upload Your Project Files

From your project folder:

```
C:\Users\tejas\Desktop\Phishing_Email_Detection_Project\Spam_Email_Detection\
```

Upload these files/folders to GitHub:

| File/Folder | Include? | Notes |
|-------------|----------|-------|
| `app/app.py` | ✅ Yes | Main Streamlit app |
| `requirements.txt` | ✅ Yes | Python dependencies |
| `README.md` | ✅ Yes | Project documentation |
| `DEPLOYMENT.md` | ✅ Yes | This guide |
| `models/tfidf_vectorizer.joblib` | ✅ Yes | Required for predictions |
| `models/final_svm_model.joblib` | ✅ Yes | Required for predictions |
| `models/final_xgboost_model.joblib` | ✅ Yes | Required for predictions |
| `models/hybrid_meta_classifier.joblib` | ✅ Yes | Required for predictions |
| `models/svm_model.joblib` | ✅ Optional | Original SVM model |
| `models/xgboost_model.joblib` | ✅ Optional | Original XGBoost model |
| `dataset/` | ⚠️ Optional | Can include if small |
| `results/` | ⚠️ Optional | Results and figures |
| `src/` | ⚠️ Optional | Training pipeline scripts |
| `.cph/` | ❌ No | Cache files |
| `__pycache__/` | ❌ No | Python cache |

**Note:** The `.gitignore` I created excludes `.cph/`, `__pycache__/`, `.DS_Store`, etc.

---

## Step 2: Deploy on Streamlit Cloud

1. Go to https://share.streamlit.io/
2. Sign in with your GitHub account
3. Click **"New app"**
4. Fill in the deployment settings:

   | Setting | Value |
   |---------|-------|
   | **Repository** | `your-username/spam-email-detection` |
   | **Branch** | `main` |
   | **Main file path** | `app/app.py` |

5. Click **"Deploy!"**

Streamlit will:
- Install dependencies from `requirements.txt`
- Load your model files from `models/`
- Start the app

**Deployment usually takes 1–3 minutes.**

---

## Step 3: Your Public URL

Once deployed, Streamlit Cloud gives you a URL like:

```
https://spam-email-detection-yourusername.streamlit.app/
```

Share this link anywhere — on your resume, in your project report, or with classmates.

---

## Step 4: Updating Your App

To update the app after making changes:

1. Push changes to your GitHub repository
2. Streamlit Cloud automatically detects the push
3. It re-deploys the updated version (usually within 1–2 minutes)

You can also manually trigger a redeploy from the Streamlit Cloud dashboard.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'streamlit'` | Ensure `streamlit` is in `requirements.txt` |
| `FileNotFoundError` for model files | Upload all `.joblib` files to GitHub under `models/` |
| App shows blank page | Check Streamlit Cloud logs for errors |
| Deployment takes too long | Keep dataset/results folders small; exclude unnecessary files |

---

## Free Tier Limitations

Streamlit Cloud free tier:
- ✅ Unlimited public apps
- ✅ Automatic GitHub sync
- ✅ SSL (HTTPS)
- ⚠️ App sleeps after inactivity (wakes on first visit)
- ⚠️ Public repositories only

---

## Alternative: If You Want a Private Repo

Streamlit Cloud free tier requires public repositories. If you need a private repo, consider:

- **Render** — https://render.com/ (free tier available)
- **Railway** — https://railway.app/ (free trial)
- **PythonAnywhere** — https://www.pythonanywhere.com/ (free tier)

These require slightly different configuration but support private repos.