# 📥 Dataset Download Guide

This repository does **not include the full dataset** due to size limitations.  
A **sample dataset** is provided for reference.

---

## 📌 Sample Dataset

The file below is included in this repository:

FinalDataSet.csv

👉 This is a **sample dataset** to demonstrate:
- Data structure
- Column format
- Label representation

---

## 📂 Where to Place the Full Dataset

After downloading the full dataset, place it in:

data/raw/

Recommended filename:

fake_news_dataset.csv

---

## 🌐 How to Get the Full Dataset

### 🔹 Kaggle

1. Install Kaggle CLI:
   pip install kaggle

2. Set up your API key (`kaggle.json`)

3. Download dataset:
   kaggle datasets download -d <dataset-name>

4. Extract files into:
   data/raw/

---

## ⚠️ Important Notes

- ❌ Full dataset is not uploaded to GitHub
- ✅ Use the sample file to understand format
- ✅ Ensure your dataset matches the same structure

---

## ✅ Expected Data Format

Your dataset should include:

- Text (tweet/news content)
- Label (REAL / FAKE)
- Optional:
  - Likes / Retweets
  - User metadata (followers, verified, etc.)

---

## 🚀 Quick Start

1. Download dataset  
2. Place in `data/raw/`  
3. Run your preprocessing / training scripts  
