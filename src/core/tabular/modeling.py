"""Modèle prédictif de référence (baseline) avec bonnes pratiques :

- tout le prétraitement est DANS le pipeline (pas de fuite de données) ;
- validation croisée stratifiée + jeu de test séparé ;
- comparaison systématique à un modèle naïf (Dummy) ;
- importance des variables par permutation (agnostique au modèle).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_STATE
from src.core.exceptions import ModelingError
from src.core.tabular.loader import column_kinds
from src.core.utils import timed

CLASSIFIERS = {
    "Régression logistique": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Forêt aléatoire": lambda: RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
    ),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(random_state=RANDOM_STATE),
}
REGRESSORS = {
    "Ridge": lambda: Ridge(alpha=1.0),
    "Forêt aléatoire": lambda: RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
    "Gradient boosting": lambda: HistGradientBoostingRegressor(random_state=RANDOM_STATE),
}


@dataclass(slots=True)
class ModelReport:
    task: str
    model_name: str
    cv_scores: pd.DataFrame
    test_metrics: dict[str, float]
    baseline_metrics: dict[str, float]
    importances: pd.DataFrame
    confusion: pd.DataFrame | None
    predictions: pd.DataFrame
    n_train: int
    n_test: int
    dropped_columns: list[str]


def detect_task(y: pd.Series) -> str:
    """Classification si cible non numérique ou peu de valeurs distinctes."""
    y = y.dropna()
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    return "classification" if y.nunique() <= min(10, max(2, len(y) // 20)) else "regression"


def _add_date_features(X: pd.DataFrame, date_cols: list[str]) -> pd.DataFrame:
    X = X.copy()
    for col in date_cols:
        d = pd.to_datetime(X.pop(col))
        X[f"{col}_annee"] = d.dt.year
        X[f"{col}_mois"] = d.dt.month
        X[f"{col}_jour_semaine"] = d.dt.day_of_week
    return X


def prepare_features(df: pd.DataFrame, target: str, features: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Sélectionne les variables utilisables et écarte identifiants / texte libre."""
    kinds = column_kinds(df[features])
    dropped = kinds["text"]
    keep = [c for c in features if c not in dropped and c != target]
    X = _add_date_features(df[keep], [c for c in kinds["datetime"] if c in keep])
    for col in X.columns:
        if pd.api.types.is_bool_dtype(X[col]):
            X[col] = X[col].astype(float)
    return X, dropped


def build_pipeline(X: pd.DataFrame, estimator: object) -> Pipeline:
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in X.columns if c not in numeric]
    pre = ColumnTransformer(
        [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("preprocess", pre), ("model", estimator)])


@timed
def train_and_evaluate(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    model_name: str,
    test_size: float = 0.2,
    log_target: bool = False,
) -> ModelReport:
    """`log_target` : modélise log(1+y) (cible positive très asymétrique : montants, prix…)."""
    data = df.dropna(subset=[target])
    if len(data) < 30:
        raise ModelingError("Au moins 30 lignes avec une cible renseignée sont nécessaires.")
    y = data[target]
    task = detect_task(y)
    X, dropped = prepare_features(data, target, features)
    if X.shape[1] == 0:
        raise ModelingError("Aucune variable explicative exploitable.")

    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype("object").where(X[col].notna(), np.nan)

    if task == "classification":
        y = y.astype(str)
        counts = y.value_counts()
        if counts.min() < 2:
            rare = counts[counts < 2].index.tolist()
            raise ModelingError(f"Classes trop rares (1 seul exemple) : {rare}. Regroupez-les.")
        estimator = CLASSIFIERS[model_name]()
        baseline = DummyClassifier(strategy="most_frequent")
        n_splits = int(min(5, counts.min()))
        cv = StratifiedKFold(n_splits=max(n_splits, 2), shuffle=True, random_state=RANDOM_STATE)
        scoring = {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "f1_macro": "f1_macro"}
        stratify = y
    else:
        y = y.astype(float)
        estimator = REGRESSORS[model_name]()
        baseline = DummyRegressor(strategy="median" if log_target else "mean")
        if log_target:
            if (y < 0).any():
                raise ModelingError("Transformation log impossible : la cible contient des valeurs négatives.")
            estimator = TransformedTargetRegressor(regressor=estimator, func=np.log1p, inverse_func=np.expm1)
        cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        scoring = {"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}
        stratify = None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=stratify
    )
    pipe = build_pipeline(X_train, estimator)
    cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    cv_scores = pd.DataFrame(
        {
            k.removeprefix("test_"): (-v if k.endswith(("mae", "rmse")) else v)
            for k, v in cv_res.items()
            if k.startswith("test_")
        }
    )

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    base_pipe = build_pipeline(X_train, baseline).fit(X_train, y_train)
    y_base = base_pipe.predict(X_test)

    if task == "classification":
        test_metrics = _clf_metrics(y_test, y_pred)
        baseline_metrics = _clf_metrics(y_test, y_base)
        labels = sorted(y.unique())
        confusion = pd.DataFrame(confusion_matrix(y_test, y_pred, labels=labels), index=labels, columns=labels)
        scorer = "f1_macro"
    else:
        test_metrics = _reg_metrics(y_test, y_pred)
        baseline_metrics = _reg_metrics(y_test, y_base)
        confusion = None
        scorer = "r2"

    perm = permutation_importance(pipe, X_test, y_test, n_repeats=8, random_state=RANDOM_STATE, scoring=scorer, n_jobs=1)
    importances = (
        pd.DataFrame({"variable": X.columns, "importance": perm.importances_mean, "écart-type": perm.importances_std})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    predictions = pd.DataFrame({"réel": y_test, "prédit": y_pred}, index=X_test.index)
    return ModelReport(
        task=task,
        model_name=model_name,
        cv_scores=cv_scores,
        test_metrics=test_metrics,
        baseline_metrics=baseline_metrics,
        importances=importances,
        confusion=confusion,
        predictions=predictions,
        n_train=len(X_train),
        n_test=len(X_test),
        dropped_columns=dropped,
    )


def _clf_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def _reg_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "r2": r2_score(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
    }
