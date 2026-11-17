"""Builds and runs GLUCO-PILOT_Preprocessing_EDA.ipynb (Milestone-2, question 11).

    engine\\.venv\\Scripts\\python milestone2\\build_notebook.py
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
OUT = HERE / "GLUCO-PILOT_Preprocessing_EDA.ipynb"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("# GLUCO-PILOT AI: Preprocessing & EDA\n"
       "**Project:** multimodal diabetes prediction, lifestyle coaching and doctor-in-the-loop triage.  \n"
       "**UN-SDG 3:** Good Health and Well-being.\n\n"
       "This notebook covers:\n"
       "1. **Pima Indians Diabetes dataset** (768 people): used by the website's *Prediction* page.\n"
       "2. **Synthetic multimodal cohort** (1,000 patients: CGM every 15 min for 30 days, typed meals, profiles): used by the forecasting and NLP models.\n\n"
       "Sources: Pima: https://github.com/jbrownlee/Datasets/blob/master/pima-indians-diabetes.csv. "
       "The synthetic cohort schema is modelled on OhioT1DM, DiaTrend, HUPA-UCM, GlucoBench, MIMIC-IV and USDA FoodData Central."),
    code("import warnings; warnings.filterwarnings('ignore')\n"
         "from pathlib import Path\nimport numpy as np, pandas as pd\nimport matplotlib.pyplot as plt, seaborn as sns\n"
         "sns.set_theme(style='whitegrid', palette='crest')\n"
         "ROOT = Path.cwd().parent   # diabetes/\n"
         "df = pd.read_csv(ROOT / 'data' / 'diabetes.csv')\nprint(df.shape)\ndf.head()"),
    md("## 1. Dataset overview"),
    code("df.info()"),
    code("df.describe().T.round(2)"),
    code("ax = df['Outcome'].value_counts().rename({0: 'No diabetes', 1: 'Diabetes'}).plot.bar(color=['#1FB5A3', '#FF8C61'], rot=0)\n"
         "ax.set_title('Class balance'); ax.set_ylabel('People')\nfor p in ax.patches: ax.annotate(int(p.get_height()), (p.get_x() + .2, p.get_height() + 5))\nplt.show()\n"
         "print(df['Outcome'].value_counts(normalize=True).round(3))"),
    md("## 2. Preprocessing\n"
       "### 2.1 Hidden missing values\nIn this dataset a value of **0** for Glucose, BloodPressure, SkinThickness, Insulin or BMI is physically impossible, "
       "so it really means *missing*."),
    code("ZERO_AS_MISSING = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']\n"
         "zeros = (df[ZERO_AS_MISSING] == 0).sum().to_frame('zero_count')\nzeros['percent'] = (zeros['zero_count'] / len(df) * 100).round(1)\nzeros"),
    code("clean = df.copy()\nclean[ZERO_AS_MISSING] = clean[ZERO_AS_MISSING].replace(0, np.nan)\n"
         "ax = clean.isna().mean().mul(100).sort_values().plot.barh(color='#0E7C86')\nax.set_title('Missing values after 0 -> NaN (%)'); plt.show()"),
    md("### 2.2 Imputation\nMedians are robust to the skewed distributions seen below. In the trained model this happens inside a scikit-learn `Pipeline` "
       "(fitted on the training split only, so there is no data leakage). Here we show the effect on the full table."),
    code("from sklearn.impute import SimpleImputer\nimp = SimpleImputer(strategy='median')\n"
         "imputed = clean.copy()\nimputed[ZERO_AS_MISSING] = imp.fit_transform(clean[ZERO_AS_MISSING])\n"
         "print('missing after imputation:', int(imputed.isna().sum().sum()))\nimputed[ZERO_AS_MISSING].describe().T.round(1)"),
    md("### 2.3 Outliers (IQR rule)"),
    code("feats = [c for c in df.columns if c != 'Outcome']\nq1, q3 = imputed[feats].quantile(.25), imputed[feats].quantile(.75)\niqr = q3 - q1\n"
         "outliers = ((imputed[feats] < q1 - 1.5 * iqr) | (imputed[feats] > q3 + 1.5 * iqr)).sum()\noutliers.to_frame('outliers (IQR)')"),
    code("fig, axes = plt.subplots(2, 4, figsize=(16, 7))\nfor ax, c in zip(axes.ravel(), feats):\n"
         "    sns.boxplot(data=imputed, x='Outcome', y=c, ax=ax, palette=['#1FB5A3', '#FF8C61']); ax.set_title(c)\nplt.tight_layout(); plt.show()"),
    md("Outliers are kept: they are plausible clinical values (e.g. very high insulin). A `StandardScaler` handles scale differences for the logistic regression."),
    md("### 2.4 Feature engineering\nThe website also uses clinical categories that patients understand."),
    code("fe = imputed.copy()\nfe['BMI_class'] = pd.cut(fe['BMI'], [0, 18.5, 25, 30, 100], labels=['Underweight', 'Healthy', 'Overweight', 'Obese'])\n"
         "fe['Glucose_class'] = pd.cut(fe['Glucose'], [0, 140, 200, 1000], labels=['Normal (<140)', 'Prediabetes (140-199)', 'Diabetes (>=200)'])\n"
         "fe['Age_group'] = pd.cut(fe['Age'], [20, 30, 40, 50, 100], labels=['21-30', '31-40', '41-50', '51+'])\n"
         "pd.crosstab(fe['Glucose_class'], fe['Outcome'], normalize='index').round(2).rename(columns={0: 'No diabetes', 1: 'Diabetes'})"),
    md("### 2.5 Train / test split + scaling"),
    code("from sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler\n"
         "X, y = clean[feats], clean['Outcome']\nX_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)\n"
         "imp = SimpleImputer(strategy='median').fit(X_tr)\nsc = StandardScaler().fit(imp.transform(X_tr))\n"
         "X_tr_p, X_te_p = sc.transform(imp.transform(X_tr)), sc.transform(imp.transform(X_te))\n"
         "print('train', X_tr_p.shape, ' test', X_te_p.shape, ' diabetes share train/test:', round(y_tr.mean(), 3), round(y_te.mean(), 3))"),
    md("## 3. Exploratory Data Analysis"),
    code("fig, axes = plt.subplots(2, 4, figsize=(16, 7))\nfor ax, c in zip(axes.ravel(), feats):\n"
         "    sns.histplot(data=imputed, x=c, hue='Outcome', kde=True, ax=ax, palette=['#1FB5A3', '#FF8C61'], element='step')\n"
         "plt.suptitle('Feature distributions by outcome', y=1.01, fontsize=14); plt.tight_layout(); plt.show()"),
    code("plt.figure(figsize=(9, 7))\nsns.heatmap(imputed.corr(), annot=True, fmt='.2f', cmap='crest', square=True)\nplt.title('Correlation matrix'); plt.show()"),
    code("imputed.corr()['Outcome'].drop('Outcome').sort_values(ascending=False).round(3).to_frame('correlation with diabetes')"),
    code("fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))\nfor ax, c in zip(axes, ['BMI_class', 'Glucose_class', 'Age_group']):\n"
         "    fe.groupby(c, observed=True)['Outcome'].mean().mul(100).plot.bar(ax=ax, color='#FF8C61', rot=15)\n"
         "    ax.set_ylabel('% with diabetes'); ax.set_title(f'Diabetes rate by {c}')\nplt.tight_layout(); plt.show()"),
    code("sns.scatterplot(data=imputed, x='Glucose', y='BMI', hue='Outcome', palette=['#1FB5A3', '#FF8C61'], alpha=.7)\n"
         "plt.axvline(140, ls='--', c='grey'); plt.axhline(30, ls='--', c='grey'); plt.title('Glucose vs BMI'); plt.show()"),
    md("**Key findings (Pima):**\n- About 35% of people have diabetes, so the classes are imbalanced: use a stratified split and report ROC-AUC / F1, not only accuracy.\n"
       "- Glucose is by far the strongest single predictor, followed by BMI, Age and Pregnancies.\n"
       "- Insulin and SkinThickness have many hidden missing values (49% and 30%), so they are imputed and given less weight.\n"
       "- The diabetes rate rises sharply with glucose class, obesity and age, which matches the ADA risk factors."),
    md("## 4. Synthetic multimodal cohort (CGM + typed meals)\nGenerated by `engine/dme/data_gen.py`: 1,000 patients, 30 days, glucose every 15 minutes."),
    code("ENG = ROOT / 'engine' / 'data'\nprof = pd.read_parquet(ENG / 'profiles.parquet')\nts = pd.read_parquet(ENG / 'timeseries.parquet', columns=['patient_id', 't', 'glucose', 'steps'])\n"
         "meals = pd.read_parquet(ENG / 'meals.parquet', columns=['patient_id', 'text', 'carbs', 'gl', 'meal_type'])\n"
         "print('profiles', prof.shape, '| CGM readings', ts.shape, '| meals', meals.shape)\nprof['diabetes_type'].value_counts()"),
    code("print('CGM missing (sensor dropouts): %.2f%%' % (ts['glucose'].isna().mean() * 100))\n"
         "p = prof[prof.diabetes_type == 'T2'].patient_id.iloc[0]\ng = ts[ts.patient_id == p].head(96 * 3)\n"
         "plt.figure(figsize=(14, 3.5)); plt.plot(g['t'] / 4, g['glucose'], c='#0E7C86')\nplt.axhspan(70, 180, color='#1FB5A3', alpha=.12, label='healthy range 70-180')\n"
         "plt.xlabel('hours'); plt.ylabel('mg/dL'); plt.title(f'3 days of CGM, patient {p} (type 2)'); plt.legend(); plt.show()"),
    code("tir = ts.dropna().assign(inr=lambda d: d.glucose.between(70, 180)).groupby('patient_id')['inr'].mean().mul(100)\n"
         "tir = tir.to_frame('TIR').join(prof.set_index('patient_id')['diabetes_type'])\n"
         "sns.boxplot(data=tir, x='diabetes_type', y='TIR', order=['none', 'prediabetes', 'T2', 'T1'], palette='crest')\n"
         "plt.title('Time in healthy range (%) by group'); plt.show()"),
    code("print(meals.sample(5, random_state=1)[['text', 'carbs', 'gl']].to_string(index=False))\n"
         "sns.histplot(meals['carbs'], bins=40, color='#FF8C61'); plt.title('Carbs per meal (g)'); plt.show()"),
    md("## 5. Summary\n| Step | What was done |\n|---|---|\n| Missing values | 0 -> NaN for 5 clinical columns, median imputation (fitted on train only) |\n"
       "| Outliers | detected with IQR, kept (clinically plausible) |\n| Scaling | StandardScaler for the logistic regression |\n"
       "| Split | 80/20 stratified (Pima); 70/15/15 by patient (synthetic cohort) |\n| Features | BMI / glucose / age classes; CGM metrics (TIR, GMI, CV) and TyG index in the engine |\n\n"
       "**Next:** models in `engine/` (LSTM, BERT, XGBoost, PPO) and the website in `dashboard/`."),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
nbf.write(nb, OUT)
print("saved", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")
