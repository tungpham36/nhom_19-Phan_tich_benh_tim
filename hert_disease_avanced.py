import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix, roc_curve
)

from imblearn.over_sampling import SMOTE


# ==============================
# LOAD DATA
# ==============================
def load_data(path):
    df = pd.read_csv(path)
    print("Shape:", df.shape)
    print(df.head())
    return df


# ==============================
# PREPROCESS (FIX FULL)
# ==============================
def preprocess(df):
    # Xóa cột id nếu có
    if 'id' in df.columns:
        df = df.drop(columns=['id'])

    # Target
    y = df['num']
    y = y.apply(lambda x: 1 if x > 0 else 0)

    X = df.drop(columns=['num'])

    # Chia numeric / categorical
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns
    cat_cols = X.select_dtypes(include=['object']).columns

    # Fill missing
    X[num_cols] = SimpleImputer(strategy='mean').fit_transform(X[num_cols])
    X[cat_cols] = SimpleImputer(strategy='most_frequent').fit_transform(X[cat_cols])

    # Encode categorical
    X = pd.get_dummies(X, columns=cat_cols)

    return X, y, X.columns


# ==============================
# SPLIT + SMOTE
# ==============================
def split_balance(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    return X_train, X_test, y_train, y_test


# ==============================
# MODELS
# ==============================
def get_models():
    return {
        "SVM": SVC(probability=True),
        "RandomForest": RandomForestClassifier(class_weight='balanced'),
        "XGBoost": XGBClassifier(eval_metric='logloss')
    }


# ==============================
# TUNE XGBOOST
# ==============================
def tune_xgb(X_train, y_train):
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5],
        'learning_rate': [0.01, 0.1]
    }

    grid = GridSearchCV(
        XGBClassifier(eval_metric='logloss'),
        param_grid,
        scoring='f1',
        cv=3
    )

    grid.fit(X_train, y_train)
    print("Best params:", grid.best_params_)

    return grid.best_estimator_


# ==============================
# EVALUATE
# ==============================
def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print(classification_report(y_test, y_pred))

    return acc, f1, auc, y_pred, y_prob


# ==============================
# PLOT
# ==============================
def plot_confusion(y_test, y_pred, title):
    cm = confusion_matrix(y_test, y_pred)

    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title(title)
    plt.show()


def plot_roc(y_test, y_prob, title):
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], linestyle='--')
    plt.title(title + " ROC")
    plt.show()


# ==============================
# MAIN
# ==============================
def run(path):
    df = load_data(path)

    X, y, feature_names = preprocess(df)
    X_train, X_test, y_train, y_test = split_balance(X, y)

    models = get_models()
    results = []

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)

        acc, f1, auc, y_pred, y_prob = evaluate(model, X_test, y_test)

        plot_confusion(y_test, y_pred, name)
        plot_roc(y_test, y_prob, name)

        results.append([name, acc, f1, auc])

    # Tune XGB
    print("\nTuning XGBoost...")
    best = tune_xgb(X_train, y_train)

    acc, f1, auc, y_pred, y_prob = evaluate(best, X_test, y_test)
    results.append(["XGB_Tuned", acc, f1, auc])

    # Show result
    df_res = pd.DataFrame(results, columns=["Model", "Acc", "F1", "AUC"])
    print("\nFINAL:")
    print(df_res.sort_values(by="F1", ascending=False))


# ==============================
# RUN
# ==============================
if __name__ == "__main__":
    run("heart_disease_uci.csv")