# Titanic Survival Prediction 🚢
# A beginner machine learning project using classification

# ── Imports ────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

print("=" * 55)
print("  TITANIC SURVIVAL PREDICTION")
print("  Learning Project — Classification with Sklearn")
print("=" * 55)

# ── 1. Load Dataset ────────────────────────────────────────────────────────
# Using seaborn's built-in Titanic dataset (no file needed)
df = sns.load_dataset('titanic')
print(f"\n✅ Dataset loaded: {df.shape[0]} passengers, {df.shape[1]} columns")
print("\nFirst 5 rows:")
print(df.head())

# ── 2. Exploratory Data Analysis ───────────────────────────────────────────
print("\n── Missing Values ──")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\n── Survival Rate ──")
print(df['survived'].value_counts())
print(f"Overall survival rate: {df['survived'].mean():.1%}")

print("\n── Survival by Gender ──")
print(df.groupby('sex')['survived'].mean().round(3))

print("\n── Survival by Passenger Class ──")
print(df.groupby('pclass')['survived'].mean().round(3))

# ── 3. Visualisations ──────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle('Titanic — Exploratory Data Analysis', fontsize=16, fontweight='bold')

# Survival count
sns.countplot(data=df, x='survived', ax=axes[0,0], palette=['#e74c3c','#2ecc71'])
axes[0,0].set_title('Survival Count')
axes[0,0].set_xticklabels(['Did Not Survive', 'Survived'])

# Survival by gender
sns.barplot(data=df, x='sex', y='survived', ax=axes[0,1], palette='Set2')
axes[0,1].set_title('Survival Rate by Gender')
axes[0,1].set_ylabel('Survival Rate')

# Age distribution by survival
df.groupby('survived')['age'].plot(kind='hist', alpha=0.6, bins=25, ax=axes[1,0])
axes[1,0].set_title('Age Distribution by Survival')
axes[1,0].set_xlabel('Age')
axes[1,0].legend(['Did Not Survive', 'Survived'])

# Survival by class
sns.barplot(data=df, x='pclass', y='survived', ax=axes[1,1], palette='Blues_d')
axes[1,1].set_title('Survival Rate by Passenger Class')
axes[1,1].set_ylabel('Survival Rate')

plt.tight_layout()
plt.savefig('titanic_eda.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ EDA plots saved to titanic_eda.png")

# ── 4. Data Preprocessing ──────────────────────────────────────────────────
print("\n── Preprocessing ──")

# Select useful features
features = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']
df_clean = df[features + ['survived']].copy()

# Fill missing values
df_clean['age'].fillna(df_clean['age'].median(), inplace=True)
df_clean['fare'].fillna(df_clean['fare'].median(), inplace=True)
df_clean['embarked'].fillna(df_clean['embarked'].mode()[0], inplace=True)

# Encode categorical features
le = LabelEncoder()
df_clean['sex'] = le.fit_transform(df_clean['sex'])        # male=1, female=0
df_clean['embarked'] = le.fit_transform(df_clean['embarked'])

print(f"✅ Missing values handled")
print(f"✅ Categorical features encoded")

# Feature engineering — create FamilySize
df_clean['family_size'] = df_clean['sibsp'] + df_clean['parch'] + 1
df_clean['is_alone'] = (df_clean['family_size'] == 1).astype(int)
print(f"✅ New features: family_size, is_alone")

# Split features and target
X = df_clean.drop('survived', axis=1)
y = df_clean['survived']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"✅ Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── 5. Train Models ────────────────────────────────────────────────────────
print("\n── Training Models ──")

models = {
    'Logistic Regression': LogisticRegression(random_state=42),
    'Decision Tree':       DecisionTreeClassifier(max_depth=5, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {'model': model, 'accuracy': acc, 'predictions': y_pred}
    print(f"  {name:25s} → Accuracy: {acc:.4f} ({acc:.1%})")

# ── 6. Best Model Evaluation ───────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]['accuracy'])
best = results[best_name]
print(f"\n🏆 Best model: {best_name} ({best['accuracy']:.1%})")

print("\n── Classification Report ──")
print(classification_report(y_test, best['predictions'],
                             target_names=['Did Not Survive', 'Survived']))

# Confusion matrix plot
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle(f'Model Results — {best_name}', fontsize=14, fontweight='bold')

cm = confusion_matrix(y_test, best['predictions'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Did Not Survive','Survived'],
            yticklabels=['Did Not Survive','Survived'])
axes[0].set_title('Confusion Matrix')
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')

# Feature importance (Random Forest)
rf = results['Random Forest']['model']
feat_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=True)
feat_imp.plot(kind='barh', ax=axes[1], color='steelblue')
axes[1].set_title('Feature Importance (Random Forest)')
axes[1].set_xlabel('Importance Score')

plt.tight_layout()
plt.savefig('titanic_results.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Results saved to titanic_results.png")

# ── 7. Make a Prediction ───────────────────────────────────────────────────
print("\n── Sample Prediction ──")
# A 25-year-old woman, 1st class, travelling alone
sample = pd.DataFrame([[1, 0, 25, 0, 0, 100, 0, 1, 0]], columns=X.columns)
sample_scaled = scaler.transform(sample)
prediction = best['model'].predict(sample_scaled)[0]
probability = best['model'].predict_proba(sample_scaled)[0]

print("Passenger: 25-year-old woman, 1st class, travelling alone")
print(f"Prediction: {'✅ SURVIVED' if prediction == 1 else '❌ Did Not Survive'}")
print(f"Confidence: {max(probability):.1%}")

print("\n" + "=" * 55)
print("  Project complete! Check the PNG files for plots.")
print("=" * 55)
