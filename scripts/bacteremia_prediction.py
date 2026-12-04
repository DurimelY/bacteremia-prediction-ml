# Group 3 — Medical Data Science Challenge 1, University of Strasbourg (2026).
# Python export of the original group notebook; no patient-level data included.

import os
import sys
import warnings
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, QuantileTransformer

warnings.filterwarnings('ignore')

# PARAMÈTRES GLOBAUX
TRAIN_FILE = 'bacteriemie.csv.gz'
TEST_FILE = 'bacteriemie_test.csv.gz'
MODEL_FILE = 'modele_final.pkl'
OUTPUT_FILE = 'Groupe3_Abelard.csv'  # fichier rendu : colonnes ID et pred (0/1)
TARGET_COL = 'BloodCulture'
SEED = 42
N_FOLDS = 5
N_REPEATS = 1

# 1. FEATURE ENGINEERING CLINIQUE
def create_advanced_features(df):
    """Ratios cliniques + nombre d'analyses non prescrites."""
    X = df.copy()
    eps = 1e-6

    X['NB_MISSING'] = X.isna().sum(axis=1)

    def pos(col):
        return X[col].clip(lower=0)

    if {'NEU', 'LYM'} <= set(X.columns):
        X['NLR'] = X['NEU'] / (pos('LYM') + eps)
    if {'PLT', 'LYM'} <= set(X.columns):
        X['PLR'] = X['PLT'] / (pos('LYM') + eps)
    if {'CRP', 'ALB'} <= set(X.columns):
        X['CRP_ALB'] = X['CRP'] / (pos('ALB') + eps)
    if {'WBC', 'CRP'} <= set(X.columns):
        X['WBC_CRP'] = np.log1p(pos('WBC') * pos('CRP'))
    if {'BUN', 'CREA'} <= set(X.columns):
        X['BUN_CREA'] = X['BUN'] / (pos('CREA') + eps)
    if {'PLT', 'WBC'} <= set(X.columns):
        X['PLT_WBC'] = X['PLT'] / (pos('WBC') + eps)

    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    return X

# 2. MODÈLES DE BASE ET PIPELINES
def make_preprocessor(X_sample):
    """NaN natifs conservés + indicateurs d'absence + one-hot du sexe."""
    X_tmp = create_advanced_features(X_sample.head(5))
    cat = [c for c in ['SEX'] if c in X_tmp.columns]
    num = [c for c in X_tmp.columns if c not in cat]

    num_pipe = FeatureUnion([
        ('values', FunctionTransformer(validate=False)),
        ('missing_ind', MissingIndicator(error_on_new=False)),
    ])
    return ColumnTransformer([
        ('cat', Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ]), cat),
        ('num', num_pipe, num),
    ])


def base_models():
    hgb1 = HistGradientBoostingClassifier(
        max_iter=1000, learning_rate=0.018, min_samples_leaf=40,
        l2_regularization=5.0, early_stopping=True, validation_fraction=0.15,
        n_iter_no_change=30, random_state=SEED)
    hgb2 = HistGradientBoostingClassifier(
        max_iter=1000, learning_rate=0.03, min_samples_leaf=25,
        max_leaf_nodes=20, l2_regularization=8.0, max_features=0.75,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=30,
        random_state=123)
    rf = RandomForestClassifier(
        n_estimators=500, max_depth=12, min_samples_leaf=15,
        max_features='sqrt', n_jobs=1, random_state=SEED)
    lr = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('quantile', QuantileTransformer(
            n_quantiles=200, output_distribution='normal', random_state=SEED)),
        ('clf', LogisticRegression(C=0.05, max_iter=3000)),
    ])
    return {'hgb1': hgb1, 'hgb2': hgb2, 'rf': rf, 'logreg': lr}


def build_pipelines(X_sample):
    """Un pipeline complet (feature eng. + prétraitement + modèle) par modèle."""
    prep = make_preprocessor(X_sample)
    return {
        name: Pipeline([
            ('feat_eng', FunctionTransformer(create_advanced_features, validate=False)),
            ('prep', clone(prep)),
            ('clf', model),
        ])
        for name, model in base_models().items()
    }

# 3. BLEND (poids appris sur les prédictions out-of-fold) ET SEUIL
def simplex_grid(n, step=0.05):
    k = int(round(1 / step))
    for c in product(range(k + 1), repeat=n - 1):
        if sum(c) <= k:
            yield np.array(list(c) + [k - sum(c)]) / k

def learn_weights(y, oof, names):
    """Poids >= 0, somme = 1, qui maximisent l'AUC-PR du blend OOF."""
    P = np.column_stack([oof[n] for n in names])
    best_w, best_s = None, -1
    for w in simplex_grid(len(names)):
        s = average_precision_score(y, P @ w)
        if s > best_s:
            best_w, best_s = w, s
    return {n: float(w) for n, w in zip(names, best_w)}


def blend(probs, weights):
    return sum(weights[n] * probs[n] for n in weights)


def choose_threshold(y, p):
    """Centre du plateau de la courbe F1 avec une grille plus fine."""
    grid = np.linspace(0.05, 0.60, 551)
    f1s = np.array([f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid])
    smooth = np.convolve(f1s, np.ones(11) / 11, mode='same')
    return float(grid[np.argmax(smooth)])

# 4. PRÉDICTION SUR NOUVELLES DONNÉES
def predict_new_data(filepath, model_path=MODEL_FILE):
    X_test = pd.read_csv(filepath)
    if 'ID' in X_test.columns:
        X_test = X_test.drop(columns=['ID'])

    saved = joblib.load(model_path)
    probs = {n: p.predict_proba(X_test)[:, 1] for n, p in saved['pipelines'].items()}
    return (blend(probs, saved['weights']) >= saved['threshold']).astype(int)


def write_predictions(filepath):
    df_test = pd.read_csv(filepath)
    preds = predict_new_data(filepath)
    out = pd.DataFrame({
        'ID': df_test['ID'] if 'ID' in df_test.columns else range(len(preds)),
        'pred': preds,
    })
    out.to_csv(OUTPUT_FILE, index=False)
    print(f"\n'{OUTPUT_FILE}' généré : {out.shape}, "
          f'{out.pred.mean():.1%} de positifs')

# 5. ENTRAÎNEMENT

def train():
    # 1. Data loading
    print("Chargement des données d'entraînement...")
    df = pd.read_csv(TRAIN_FILE)
    X = df.drop(columns=[TARGET_COL, 'ID'])
    y = df[TARGET_COL].map({'no': 0, 'yes': 1})
    print(f'Prévalence des positifs : {y.mean():.3f}')

    # 2. Data spliting
    # Validation croisée stratifiée à N_FOLDS plis (voir la boucle ci-dessous) : chaque patient
    # est prédit par des modèles entraînés sans lui.

    # 3. Data preprocessing
    # Feature engineering clinique + prétraitement, encapsulés dans chaque pipeline (sections 1 et 2)
    pipes = build_pipelines(X)

    # 4. Model
    # 4 modèles de base (hgb1, hgb2, rf, logreg) combinés par un blend pondéré (section 3)
    names = list(pipes)

    # 5. Training / Prediction

    # Prédictions out-of-fold de chaque modèle (moyennées sur les répétitions)
    oof = {n: np.zeros(len(y)) for n in names}
    for r in range(N_REPEATS):
        cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED + r)
        for n in names:
            print(f'  CV {N_FOLDS} plis (répétition {r + 1}) : {n}')
            oof[n] += cross_val_predict(
                pipes[n], X, y, cv=cv, method='predict_proba', n_jobs=-1
            )[:, 1] / N_REPEATS

    print('\nAUC-PR par modèle (out-of-fold) :')
    for n in names:
        print(f'  {n:7s} AUC-PR {average_precision_score(y, oof[n]):.4f} | '
              f'AUC-ROC {roc_auc_score(y, oof[n]):.4f}')

    weights = learn_weights(y, oof, names)
    print('\nPoids du blend :', {k: round(v, 2) for k, v in weights.items()})

    p_oof = blend(oof, weights)
    thr = choose_threshold(y, p_oof)
    pred = (p_oof >= thr).astype(int)

    # 6 Performance evaluation
    print(f'\n=== Performance out-of-fold du blend (seuil {thr:.3f}) ===')
    print(f'Précision : {precision_score(y, pred, zero_division=0):.4f}')
    print(f'Rappel    : {recall_score(y, pred, zero_division=0):.4f}')
    print(f'F1-score  : {f1_score(y, pred, zero_division=0):.4f}')
    print(f'AUC-ROC   : {roc_auc_score(y, p_oof):.4f}')
    print(f'AUC-PR    : {average_precision_score(y, p_oof):.4f} (hasard = {y.mean():.3f})')
    print(f'Brier     : {brier_score_loss(y, p_oof):.4f}')

    # Fin de l'étape 5 : entraînement final sur 100 % des patients et prédiction des nouveaux
    print("\nEntraînement final sur l'ensemble des données...")

    fitted = [clone(pipes[n]).fit(X, y) for n in names]
    joblib.dump(
        {'pipelines': dict(zip(names, fitted)), 'weights': weights, 'threshold': thr},
        MODEL_FILE,
    )
    print(f"Modèle sauvegardé sous '{MODEL_FILE}'")

    if os.path.exists(TEST_FILE):
        write_predictions(TEST_FILE)



if __name__ == '__main__':
    if len(sys.argv) > 1 and not sys.argv[1].startswith('-f'):
        print(f'Évaluation en cours sur le fichier : {sys.argv[1]}')
        write_predictions(sys.argv[1])
    else:
        train()
