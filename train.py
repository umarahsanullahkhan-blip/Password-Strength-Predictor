"""Password strength: cleaning, feature extraction, model selection, training.
Usage: python train.py data.csv"""
import sys
import pandas as pd, joblib
from features import features
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# ---- Cleaning ----
df = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False, encoding="utf-8", encoding_errors="replace")
print("raw rows:", len(df))
def drop(mask, why):
    global df
    print(f"removed {int(mask.sum()):>5}  {why}")
    df = df[~mask]

extra = [c for c in df.columns if c not in ("password", "strength")]
drop((df[extra] != "").any(axis=1), "misaligned rows with data in stray columns")
df = df[["password", "strength"]]
drop(~df.strength.isin(["0", "1", "2"]), "missing/invalid target")
drop(df.password.str.strip().str.lower().isin(["", "nan", "null", "none"]), "NaN/empty password")
drop(~df.password.map(lambda s: s.isascii() and s.isprintable()), "non-ASCII/non-printable password")
drop(df.groupby("password").strength.transform("nunique") > 1, "same password with conflicting labels")
drop(df.duplicated("password"), "duplicates")
print("clean rows:", len(df))

# ---- Features (see features.py) ----
X, y = features(df.password), df.strength.astype(int)
print("class counts:", y.value_counts().sort_index().to_dict())
X.assign(strength=y).to_csv("features.csv", index=False)  # no raw passwords

# ---- Model selection: 70 / 15 / 15 stratified ----
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42)
models = {
    "baseline (majority)": DummyClassifier(),
    "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "decision tree": DecisionTreeClassifier(random_state=42),
    "random forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "hist gradient boosting": HistGradientBoostingClassifier(random_state=42),
}
scores = {}
for name, m in models.items():
    p = m.fit(X_tr, y_tr).predict(X_va)
    scores[name] = f1_score(y_va, p, average="macro")
    print(f"{name:24s} val accuracy={accuracy_score(y_va, p):.5f}  macro-F1={scores[name]:.5f}")

# prefer the simplest model within 0.001 of the best
order = ["logistic regression", "decision tree", "random forest", "hist gradient boosting"]
best = next(n for n in order if scores[n] >= max(scores.values()) - 0.001)
model = models[best]
p = model.predict(X_te)
print("\nselected:", best)
print("test accuracy=%.5f macro-F1=%.5f" % (accuracy_score(y_te, p), f1_score(y_te, p, average="macro")))
print(classification_report(y_te, p, digits=4))
print(confusion_matrix(y_te, p))

# which features matter
for cols in (["length"], ["uppercase", "lowercase", "numeric", "special"]):
    m = DecisionTreeClassifier(random_state=42).fit(X_tr[cols], y_tr)
    print("tree using", cols, "val macro-F1=%.4f" % f1_score(y_va, m.predict(X_va[cols]), average="macro"))
if hasattr(model, "feature_importances_"):
    print(dict(zip(X.columns, model.feature_importances_.round(4))))

joblib.dump(model, "model.joblib", compress=3)
