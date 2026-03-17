# 🚢 Titanic Survival Prediction

A beginner machine learning project that predicts whether a passenger would have survived the Titanic disaster using classification algorithms.

## 📌 What I Learned
- How to do **Exploratory Data Analysis (EDA)** with pandas and seaborn
- How to handle **missing values** and **encode categorical features**
- How to build and compare **Logistic Regression**, **Decision Tree**, and **Random Forest** classifiers
- How to evaluate models using **accuracy, confusion matrix, and classification report**
- The concept of **feature importance** — which factors matter most for survival

## 📊 Dataset
Uses the [Titanic dataset](https://www.kaggle.com/c/titanic) (also available via `seaborn.load_dataset('titanic')`).

- **891 passengers**, 12 features
- Target: `survived` (0 = No, 1 = Yes)

## 🔑 Key Findings
- **Women had a ~74% survival rate** vs men at ~19%
- **1st class passengers** survived at nearly double the rate of 3rd class
- **Age** was less predictive than gender and class
- **Random Forest** achieved the highest accuracy (~83%)

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| Python | Core language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Seaborn / Matplotlib | Visualisation |
| Scikit-learn | ML models & evaluation |

## 🚀 How to Run

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/titanic-survival-prediction.git
cd titanic-survival-prediction

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn

# Run
python titanic_survival.py
```

## 📁 Output Files
- `titanic_eda.png` — EDA charts (survival by gender, class, age)
- `titanic_results.png` — Confusion matrix + feature importance

## 📈 Results
| Model | Accuracy |
|-------|----------|
| Logistic Regression | ~80% |
| Decision Tree | ~79% |
| **Random Forest** | **~83%** |

## 🧠 What's Next?
- Tune hyperparameters with GridSearchCV
- Try XGBoost or SVM
- Add cross-validation for more reliable evaluation
