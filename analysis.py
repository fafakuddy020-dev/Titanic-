import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

sns.set_style("whitegrid")
FIG = "figures"
stats_out = {}

# ---------------- Task 1: Data Acquisition ----------------
df = pd.read_csv("data/titanic.csv")
stats_out["shape"] = df.shape
stats_out["columns"] = list(df.columns)
stats_out["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}
stats_out["head"] = df.head().to_dict(orient="records")

# ---------------- Task 2: Data Cleaning ----------------
missing_before = df.isnull().sum().to_dict()
stats_out["missing_before"] = missing_before

duplicates = int(df.duplicated().sum())
stats_out["duplicates"] = duplicates
df = df.drop_duplicates()

# Handle missing values
median_age = df["Age"].median()
df["Age"] = df["Age"].fillna(median_age)
stats_out["median_age_used"] = median_age

mode_embarked = df["Embarked"].mode()[0]
df["Embarked"] = df["Embarked"].fillna(mode_embarked)
stats_out["mode_embarked_used"] = mode_embarked

# Cabin has too many missing values -> drop column, keep a HasCabin flag
df["HasCabin"] = df["Cabin"].notnull().astype(int)
df = df.drop(columns=["Cabin"])

missing_after = df.isnull().sum().to_dict()
stats_out["missing_after"] = missing_after

df.to_csv("data/titanic_cleaned.csv", index=False)

# ---------------- Task 3: Data Visualisation ----------------

# 1. Histogram of Age
plt.figure(figsize=(8, 5))
plt.hist(df["Age"], bins=30, color="#4C72B0", edgecolor="black")
plt.title("Distribution of Passenger Ages")
plt.xlabel("Age (years)")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig(f"{FIG}/1_age_histogram.png", dpi=150)
plt.close()

# 2. Bar chart of Pclass distribution
plt.figure(figsize=(7, 5))
counts = df["Pclass"].value_counts().sort_index()
plt.bar(counts.index.astype(str), counts.values, color=["#55A868", "#C44E52", "#8172B2"])
plt.title("Passenger Class Distribution")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig(f"{FIG}/2_pclass_bar.png", dpi=150)
plt.close()
stats_out["pclass_counts"] = counts.to_dict()

# 3. Boxplot of Age by Pclass
plt.figure(figsize=(8, 5))
sns.boxplot(x="Pclass", y="Age", data=df, palette="Set2", hue="Pclass", legend=False)
plt.title("Age Distribution by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Age (years)")
plt.tight_layout()
plt.savefig(f"{FIG}/3_age_pclass_boxplot.png", dpi=150)
plt.close()

# 4. Scatter plot Age vs Fare
plt.figure(figsize=(8, 5))
plt.scatter(df["Age"], df["Fare"], alpha=0.5, c="#4C72B0")
plt.title("Age vs Fare")
plt.xlabel("Age (years)")
plt.ylabel("Fare (£)")
plt.tight_layout()
plt.savefig(f"{FIG}/4_age_fare_scatter.png", dpi=150)
plt.close()

# 5. Correlation heatmap
numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()
plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Correlation Heatmap of Numerical Variables")
plt.tight_layout()
plt.savefig(f"{FIG}/5_correlation_heatmap.png", dpi=150)
plt.close()
stats_out["correlation_matrix"] = corr.round(3).to_dict()

# 6. Pairplot of selected numerical variables
selected = ["Survived", "Pclass", "Age", "Fare"]
pp = sns.pairplot(df[selected], hue="Survived", palette="husl")
pp.fig.suptitle("Pairplot of Selected Numerical Variables", y=1.02)
pp.savefig(f"{FIG}/6_pairplot.png", dpi=150)
plt.close()

# ---------------- Task 4: Statistical Analysis ----------------
desc = df.describe(include="all")
stats_out["descriptive_stats"] = json.loads(desc.to_json())

freq_sex = df["Sex"].value_counts().to_dict()
freq_survived = df["Survived"].value_counts().to_dict()
freq_embarked = df["Embarked"].value_counts().to_dict()
stats_out["freq_sex"] = freq_sex
stats_out["freq_survived"] = freq_survived
stats_out["freq_embarked"] = freq_embarked

# Correlation with Survived, excluding self
surv_corr = corr["Survived"].drop("Survived").sort_values(ascending=False)
strongest_pos = surv_corr.idxmax()
strongest_pos_val = surv_corr.max()
strongest_neg = surv_corr.idxmin()
strongest_neg_val = surv_corr.min()
stats_out["strongest_pos_corr"] = {strongest_pos: strongest_pos_val}
stats_out["strongest_neg_corr"] = {strongest_neg: strongest_neg_val}
stats_out["survived_correlations"] = surv_corr.to_dict()

# ---------------- Task 5: Machine Learning ----------------
le_sex = LabelEncoder()
le_embarked = LabelEncoder()
df["Sex_enc"] = le_sex.fit_transform(df["Sex"])
df["Embarked_enc"] = le_embarked.fit_transform(df["Embarked"])

features = ["Pclass", "Sex_enc", "Age", "SibSp", "Parch", "Fare", "Embarked_enc"]
X = df[features]
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)
report_text = classification_report(y_test, y_pred)

stats_out["accuracy"] = acc
stats_out["confusion_matrix"] = cm.tolist()
stats_out["classification_report"] = report
stats_out["classification_report_text"] = report_text
stats_out["train_size"] = len(X_train)
stats_out["test_size"] = len(X_test)
stats_out["feature_coefficients"] = dict(zip(features, model.coef_[0].tolist()))

# Confusion matrix plot
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Did Not Survive", "Survived"],
            yticklabels=["Did Not Survive", "Survived"])
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(f"{FIG}/7_confusion_matrix.png", dpi=150)
plt.close()

with open("stats_output.json", "w") as f:
    json.dump(stats_out, f, indent=2, default=str)

print("DONE")
print("Accuracy:", acc)
print("Strongest positive correlation with Survived:", strongest_pos, strongest_pos_val)
print("Strongest negative correlation with Survived:", strongest_neg, strongest_neg_val)
