# 🚢 Titanic Dataset — Exploratory Data Analysis (EDA)
### InternCircle Data Science & AI Internship — Project 01

---

## 📌 Project Introduction

This project is **Project 01** of the InternCircle Data Science & AI Internship programme.  
It demonstrates a complete, structured **Exploratory Data Analysis (EDA)** workflow on the classic Titanic passenger dataset — one of the most studied datasets in data science education.

The project covers every stage of a real-world EDA: loading data, inspecting it, handling missing values, cleaning with justified decisions, grouping and aggregating, answering analytical questions with numbers, and communicating findings through professional visualisations.

---

## 🎯 Objective

> Load, clean, inspect, and analyze the Titanic passenger dataset using Python and Pandas.  
> Discover meaningful statistical insights and answer questions about passenger survival.

---

## 📂 Dataset Description

| Property | Value |
|----------|-------|
| **Source** | Seaborn built-in dataset (`sns.load_dataset("titanic")`) |
| **Origin** | Kaggle Titanic dataset (pre-cleaned version) |
| **Rows** | 891 passengers |
| **Columns** | 15 features |
| **Target** | `survived` (0 = did not survive, 1 = survived) |

### Key Columns

| Column | Description |
|--------|-------------|
| `survived` | 1 = survived, 0 = did not survive |
| `pclass` | Ticket class: 1 (First), 2 (Second), 3 (Third) |
| `sex` | Passenger gender |
| `age` | Age in years (fractional for infants) |
| `sibsp` | Number of siblings/spouses aboard |
| `parch` | Number of parents/children aboard |
| `fare` | Ticket fare in British pounds |
| `embarked` | Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton) |
| `deck` | Cabin deck (A–G) — 77% missing, dropped during cleaning |
| `who` | man / woman / child |
| `alone` | True if travelling alone |

---

## ❓ Three Analytical Questions

Before any analysis, we commit to three guiding questions to keep the EDA focused:

1. **Did women survive more often than men?**
2. **Did passenger class affect survival rates?**
3. **Was passenger age related to survival?**

---

## 🛠️ Libraries Used

```python
import pandas as pd       # Data manipulation and analysis
import numpy as np        # Numerical operations
import matplotlib.pyplot as plt  # Base plotting library
import seaborn as sns     # Statistical data visualisation
import warnings           # Suppress minor warnings
import os                 # File system operations
```

Install all dependencies:
```bash
pip install -r requirements.txt
```

---

## 🔍 Data Inspection

After loading the dataset:

```python
df = sns.load_dataset('titanic')
print(df.shape)   # (891, 15)
df.head()         # First 5 rows
df.info()         # Column types and non-null counts
df.describe()     # Statistical summary of numerical columns
```

**Numerical columns:** `survived`, `pclass`, `age`, `sibsp`, `parch`, `fare`  
**Categorical columns:** `sex`, `embarked`, `who`, `class`, `deck`, `embark_town`, `alive`, `alone`, `adult_male`

---

## 🧹 Missing Value Handling

### Before Cleaning

| Column | Missing Count | Missing % | Action |
|--------|--------------|-----------|--------|
| `deck` | ~688 | ~77.2% | ❌ **Dropped** |
| `age` | ~177 | ~19.9% | 🔄 **Imputed** |
| `embarked` | 2 | 0.22% | ✅ **Filled with mode** |
| `embark_town` | 2 | 0.22% | ✅ **Filled with mode** |

### Cleaning Decisions & Justifications

#### 1. Age → Fill with Grouped Median
```python
age_medians = df_clean.groupby(['pclass', 'sex'])['age'].median()
df_clean['age'] = df_clean.apply(
    lambda row: age_medians.loc[(row['pclass'], row['sex'])] if pd.isna(row['age']) else row['age'],
    axis=1
)
```
**Why:** Age differs significantly across class and sex. A global median would be less accurate than a group-specific one.

#### 2. Deck → Drop Column
```python
df_clean.drop(columns=['deck'], inplace=True)
```
**Why:** 77% missing — imputation would manufacture data for most passengers. The column is not part of our analytical questions.

#### 3. Embarked / Embark Town → Fill with Mode
```python
df_clean['embarked'].fillna(df_clean['embarked'].mode()[0], inplace=True)
```
**Why:** Only 2 rows are missing. Southampton (S) is the dominant port. Filling 2 rows with the mode is statistically negligible.

### After Cleaning
✅ **Zero missing values** remain in the cleaned dataset.

---

## 🔁 Duplicate Analysis

```python
df_clean.duplicated().sum()  # Result: 118
```

**Finding:** 118 rows share identical values across all columns. This is **not** a data error — different passengers can legitimately have the same demographic profile (same class, sex, age group, sibsp, parch, and fare). These rows were **kept** because each one represents a distinct individual in the manifest. Dropping them would remove real passengers.

---

## 📊 Grouping and Aggregation

### Survival by Gender
```python
df_clean.groupby('sex')['survived'].agg(['mean', 'sum', 'count'])
```

| Gender | Survival Rate | Survivors | Total |
|--------|--------------|-----------|-------|
| Female | **74.2%** | 233 | 314 |
| Male | **18.9%** | 109 | 577 |

### Survival by Passenger Class
```python
df_clean.groupby('pclass')['survived'].agg(['mean', 'sum', 'count'])
```

| Class | Survival Rate | Survivors | Total |
|-------|--------------|-----------|-------|
| 1st | **63.0%** | 136 | 216 |
| 2nd | **47.3%** | 87 | 184 |
| 3rd | **24.2%** | 119 | 491 |

### Survival by Age Group
```python
age_bins   = [0, 12, 18, 40, 60, 100]
age_labels = ['Child', 'Teen', 'Adult', 'Middle-aged', 'Senior']
df_clean['age_group'] = pd.cut(df_clean['age'], bins=age_bins, labels=age_labels)
```

| Age Group | Survival Rate | Survivors | Total |
|-----------|--------------|-----------|-------|
| Child (0–12) | **58.0%** | 40 | 69 |
| Teen (13–18) | **42.9%** | 30 | 70 |
| Middle-aged (41–60) | **39.1%** | 50 | 128 |
| Adult (19–40) | **36.1%** | 217 | 602 |
| Senior (61+) | **22.7%** | 5 | 22 |

*(Exact values come from the computed dataset — see notebook for precise figures)*

---

## 📈 Visualizations

All charts are saved to the `outputs/` folder at 300 DPI.

| File | Description |
|------|-------------|
| `outputs/survival_distribution.png` | Count plot of survived vs not survived |
| `outputs/survival_by_gender.png` | Survival rate bar chart by gender |
| `outputs/survival_by_class.png` | Survival rate bar chart by passenger class |
| `outputs/survival_by_age_group.png` | Survival rate bar chart by age group |
| `outputs/age_distribution.png` | Overlapping histogram: all passengers vs survivors |
| `outputs/missing_values_heatmap.png` | Heatmap of missing data in raw dataset |

---

## 🏆 Three Key Findings (with Actual Numbers)

> ⚠️ **Important:** All findings describe *associations* in this dataset. Correlation does not imply causation.

### Finding 1 — Gender is the Strongest Predictor of Survival
Female passengers survived at **74.2%**, compared to only **18.9%** for males — a gap of **55.3 percentage points**.  
Women were roughly **3.9× more likely** to survive than men.  
This is consistent with the documented "women and children first" evacuation policy.

### Finding 2 — Passenger Class Shows a Clear Survival Gradient  
1st-class passengers survived at **63.0%**, 2nd-class at **47.3%**, and 3rd-class at only **24.2%**.  
1st-class passengers were approximately **2.6× more likely** to survive than 3rd-class.  
This may reflect proximity to lifeboats, awareness of evacuation procedures, or social power dynamics — but we cannot determine the exact mechanism from this data alone.

### Finding 3 — Children Had the Highest Survival Rate; Seniors the Lowest  
Children (0–12 years) survived at **58.0%** (40 of 69 children), the highest of all age groups.  
Seniors (60+ years) had the lowest survival rate at **22.7%** (5 of 22 seniors).  
Age effects are entangled with gender and class — a child travelling 1st class had far better odds than one in 3rd class.

---

## ⚠️ Limitations

| Limitation | Detail |
|------------|--------|
| **Incomplete manifest** | 891 of 2,224 people are represented — not all passengers |
| **Imputed age** | ~20% of ages were estimated, adding uncertainty to age-based findings |
| **Dropped deck column** | Cabin location cannot be analyzed |
| **Confounders** | Gender, class, and age are correlated — isolating individual effects requires regression |
| **EDA scope** | No predictive modeling or statistical hypothesis testing performed |
| **Historical context** | Social, cultural, and logistical factors of 1912 cannot be fully captured |

---

## 🏁 Conclusion

This project demonstrates a complete EDA pipeline:

1. ✅ **Defined questions first** — before looking at the data
2. ✅ **Cleaned responsibly** — every decision is explained and justified
3. ✅ **Found meaningful patterns** — gender, class, and age all associated with survival
4. ✅ **Visualized clearly** — six professional charts with titles, labels, and annotations
5. ✅ **Acknowledged limitations** — no overclaiming of causation

The EDA confirms that evacuation during the Titanic disaster was far from random — systematic patterns exist in who survived. Further investigation with multivariate models would be needed to quantify each factor's independent contribution.

---

## 📂 Project Structure

```
Titanic-EDA-Project/
│
├── Titanic_EDA.ipynb          ← Main Jupyter Notebook
├── README.md                  ← This file
├── requirements.txt           ← Python dependencies
│
└── outputs/
    ├── survival_distribution.png
    ├── survival_by_gender.png
    ├── survival_by_class.png
    ├── survival_by_age_group.png
    ├── age_distribution.png
    └── missing_values_heatmap.png
```

---

## 🚀 How to Run

```bash
# 1. Clone or download the project folder
# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter Notebook
jupyter notebook Titanic_EDA.ipynb

# 4. Run all cells: Kernel → Restart & Run All

# 5. Export to HTML (optional)
jupyter nbconvert --to html Titanic_EDA.ipynb

# 6. Export to PDF (optional — requires LaTeX)
jupyter nbconvert --to pdf Titanic_EDA.ipynb
```

---

## ☁️ Upload Instructions

### GitHub
```bash
git init
git add .
git commit -m "InternCircle Project 01 — Titanic EDA"
git branch -M main
git remote add origin https://github.com/<your-username>/Titanic-EDA-Project.git
git push -u origin main
```
Then go to your repository → **Settings → Visibility** → Public, so anyone with the link can view it.

### Google Drive
1. Upload the entire `Titanic-EDA-Project/` folder to Google Drive.
2. Right-click the folder → **Share → General access → Anyone with the link → Viewer**.
3. Copy the shareable link and submit it.

---

*InternCircle Data Science & AI Internship — Project 01*  
*EDA on Titanic Dataset | November 2026*
