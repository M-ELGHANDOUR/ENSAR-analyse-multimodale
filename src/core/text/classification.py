"""Classification de textes (demande, paiement, explication, retour…).

Trois approches complémentaires, de la plus simple à la plus « data science » :

1. **Règles par mots-clés** (aucune donnée étiquetée nécessaire) : explicable, éditable
   par le métier. `*` = suffixe libre (« rembours* » → remboursement, rembourser…).
2. **Apprentissage supervisé** (si une colonne d'étiquettes existe) : TF-IDF mots + caractères
   et régression logistique, évalué en validation croisée stratifiée et comparé à un modèle naïf.
   Les mots vides NE sont PAS retirés : « comment », « pourquoi » sont très informatifs ici.
3. **Découverte de thèmes** (non supervisé) : TF-IDF + NMF pour faire émerger les sujets.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

from src.config import RANDOM_STATE
from src.core.exceptions import ModelingError
from src.core.text.preprocessing import get_stopwords
from src.core.utils import fold, timed

UNCLASSIFIED = "Non classé"


# --------------------------------------------------------------------------- #
# 1. Règles par mots-clés
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class CategoryRule:
    name: str
    keywords: tuple[str, ...]
    weight: float = 1.0


DEFAULT_RULES: tuple[CategoryRule, ...] = (
    CategoryRule(
        "Paiement",
        (
            "paiement*",
            "payer",
            "paye*",
            "facture*",
            "factur*",
            "carte bancaire",
            "cb",
            "virement*",
            "prelevement*",
            "preleve*",
            "rembours*",
            "prix",
            "tarif*",
            "montant*",
            "euro*",
            "€",
            "abonnement*",
            "debit*",
            "transaction*",
            "devis",
            "avoir",
            "payment*",
            "invoice*",
            "refund*",
            "charged",
            "billing",
        ),
    ),
    CategoryRule(
        "Demande",
        (
            "je voudrais",
            "j aimerais",
            "je souhaite*",
            "pouvez-vous",
            "pouvez vous",
            "pourriez-vous",
            "pourriez vous",
            "est-il possible",
            "est ce possible",
            "serait-il possible",
            "demande*",
            "besoin",
            "merci de",
            "svp",
            "s il vous plait",
            "please",
            "could you",
            "can you",
            "i would like",
            "i need",
        ),
    ),
    CategoryRule(
        "Explication",
        (
            "pourquoi",
            "explique*",
            "explication*",
            "comprends pas",
            "comprend pas",
            "raison*",
            "preciser",
            "precision*",
            "clarifi*",
            "c est quoi",
            "que signifie",
            "signifie",
            "a quoi correspond*",
            "why",
            "explain*",
            "what does",
        ),
    ),
    CategoryRule(
        "Compréhension d'outil",
        (
            "comment utiliser",
            "comment faire",
            "comment on",
            "comment je",
            "fonctionnalit*",
            "application",
            "appli",
            "logiciel*",
            "outil*",
            "interface",
            "bouton*",
            "menu*",
            "parametr*",
            "configur*",
            "install*",
            "connexion",
            "connecter",
            "mot de passe",
            "identifiant*",
            "tutoriel*",
            "tuto*",
            "mode d emploi",
            "exporter",
            "importer",
            "tableau de bord",
            "how to",
            "how do i",
            "feature*",
            "settings",
            "login",
            "dashboard",
        ),
    ),
    CategoryRule(
        "Retour",
        (
            "retour*",
            "retourner",
            "renvoy*",
            "renvoi",
            "echange*",
            "echanger",
            "colis",
            "article*",
            "produit defectueux",
            "defectueu*",
            "abime*",
            "casse*",
            "mauvaise taille",
            "etiquette de retour",
            "return*",
            "exchange",
            "damaged",
            "broken",
        ),
    ),
    CategoryRule(
        "Commentaire",
        (
            "avis",
            "bravo",
            "felicit*",
            "super",
            "genial",
            "excellent*",
            "satisfait*",
            "decu*",
            "decevant*",
            "nul",
            "nulle",
            "top",
            "j adore",
            "recommande*",
            "experience",
            "merci pour",
            "service client",
            "equipe",
            "great",
            "love",
            "awesome",
            "terrible",
            "feedback",
        ),
    ),
)


def _keyword_regex(keyword: str) -> re.Pattern[str]:
    kw = fold(keyword).replace("'", " ").replace("-", " ").strip()
    body = r"\w*".join(re.escape(p) for p in kw.split("*"))
    body = re.sub(r"(\\ )+", r"[\\s'-]+", body)
    end = "" if kw.endswith("*") else r"(?!\w)"
    start = r"(?<!\w)" if kw[:1].isalnum() else ""
    return re.compile(start + body + end)


@dataclass(slots=True)
class KeywordClassifier:
    rules: Sequence[CategoryRule] = DEFAULT_RULES
    min_score: float = 1.0
    _compiled: list[tuple[CategoryRule, list[tuple[str, re.Pattern[str]]]]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._compiled = [(rule, [(kw, _keyword_regex(kw)) for kw in rule.keywords if kw.strip()]) for rule in self.rules]

    def score_one(self, text: str) -> dict[str, tuple[float, list[str]]]:
        folded = " " + fold(text).replace("'", " ") + " "
        out: dict[str, tuple[float, list[str]]] = {}
        for rule, patterns in self._compiled:
            hits = [kw for kw, p in patterns if p.search(folded)]
            if hits:
                out[rule.name] = (len(hits) * rule.weight, hits)
        return out

    def predict(self, texts: Iterable[str]) -> pd.DataFrame:
        rows = []
        order = {r.name: i for i, r in enumerate(self.rules)}
        for text in texts:
            text = "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text)
            scores = self.score_one(text)
            ranked = sorted(scores.items(), key=lambda kv: (-kv[1][0], order[kv[0]]))
            if ranked and ranked[0][1][0] >= self.min_score:
                best, (best_score, hits) = ranked[0]
                total = sum(s for s, _ in scores.values())
                confidence = best_score / total if total else 0.0
            else:
                best, best_score, hits, confidence = UNCLASSIFIED, 0.0, [], 0.0
            rows.append(
                {
                    "texte": text,
                    "catégorie": best,
                    "confiance": round(confidence, 2),
                    "mots_clés": ", ".join(hits),
                    "autres_catégories": ", ".join(name for name, _ in ranked[1:]),
                }
            )
        return pd.DataFrame(rows)


def rules_to_frame(rules: Sequence[CategoryRule]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "catégorie": [r.name for r in rules],
            "mots_clés": [", ".join(r.keywords) for r in rules],
            "poids": [r.weight for r in rules],
        }
    )


def rules_from_frame(frame: pd.DataFrame) -> list[CategoryRule]:
    rules = []
    for _, row in frame.dropna(subset=["catégorie"]).iterrows():
        name = str(row["catégorie"]).strip()
        kws = tuple(k.strip() for k in str(row.get("mots_clés", "") or "").split(",") if k.strip())
        if name and kws:
            weight = float(row.get("poids", 1.0) or 1.0)
            rules.append(CategoryRule(name, kws, weight))
    return rules


# --------------------------------------------------------------------------- #
# 2. Apprentissage supervisé
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class SupervisedReport:
    accuracy: float
    f1_macro: float
    baseline_accuracy: float
    baseline_f1_macro: float
    n_splits: int
    report: pd.DataFrame
    confusion: pd.DataFrame
    top_terms: dict[str, list[str]]
    cv_predictions: pd.DataFrame


def _build_text_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            ("mots", TfidfVectorizer(preprocessor=fold, ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            (
                "caracteres",
                TfidfVectorizer(preprocessor=fold, analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True),
            ),
        ]
    )
    return Pipeline([("features", features), ("clf", _logistic_regression(inverse_regularization=5.0))])


def _logistic_regression(inverse_regularization: float) -> LogisticRegression:
    """Régression logistique compatible scikit-learn < 1.10 (`C`) et ≥ 1.10 (`alpha = 1/C`)."""
    params = inspect.signature(LogisticRegression).parameters
    reg = {"alpha": 1 / inverse_regularization} if "alpha" in params else {"C": inverse_regularization}
    return LogisticRegression(max_iter=3000, class_weight="balanced", **reg)


class SupervisedTextClassifier:
    def __init__(self) -> None:
        self.pipeline = _build_text_pipeline()
        self.classes_: list[str] = []

    @staticmethod
    def _validate(texts: Sequence[str], labels: Sequence[str]) -> tuple[list[str], list[str], int]:
        data = pd.DataFrame({"t": list(texts), "y": list(labels)}).dropna()
        data = data[data["t"].astype(str).str.strip() != ""]
        counts = data["y"].astype(str).value_counts()
        if len(counts) < 2:
            raise ModelingError("Il faut au moins 2 catégories différentes.")
        if counts.min() < 2:
            raise ModelingError(f"Catégories avec un seul exemple : {counts[counts < 2].index.tolist()}.")
        n_splits = int(min(5, counts.min()))
        return data["t"].astype(str).tolist(), data["y"].astype(str).tolist(), n_splits

    @timed
    def evaluate(self, texts: Sequence[str], labels: Sequence[str]) -> SupervisedReport:
        X, y, n_splits = self._validate(texts, labels)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        y_pred = cross_val_predict(_build_text_pipeline(), X, y, cv=cv)
        y_base = cross_val_predict(DummyClassifier(strategy="most_frequent"), np.zeros((len(y), 1)), y, cv=cv)
        labels_sorted = sorted(set(y))
        report = pd.DataFrame(classification_report(y, y_pred, output_dict=True, zero_division=0)).T
        confusion = pd.DataFrame(
            confusion_matrix(y, y_pred, labels=labels_sorted), index=labels_sorted, columns=labels_sorted
        )
        self.fit(X, y)
        return SupervisedReport(
            accuracy=accuracy_score(y, y_pred),
            f1_macro=f1_score(y, y_pred, average="macro", zero_division=0),
            baseline_accuracy=accuracy_score(y, y_base),
            baseline_f1_macro=f1_score(y, y_base, average="macro", zero_division=0),
            n_splits=n_splits,
            report=report,
            confusion=confusion,
            top_terms=self.top_terms(),
            cv_predictions=pd.DataFrame({"texte": X, "réel": y, "prédit (CV)": y_pred}),
        )

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> SupervisedTextClassifier:
        self.pipeline.fit(list(texts), list(labels))
        self.classes_ = list(self.pipeline.classes_)
        return self

    def predict(self, texts: Sequence[str]) -> pd.DataFrame:
        if not self.classes_:
            raise ModelingError("Le modèle n'est pas entraîné.")
        texts = [str(t) for t in texts]
        proba = self.pipeline.predict_proba(texts)
        best = proba.argmax(axis=1)
        return pd.DataFrame(
            {
                "texte": texts,
                "catégorie_prédite": [self.classes_[i] for i in best],
                "probabilité": proba.max(axis=1).round(3),
            }
        )

    def top_terms(self, n: int = 8) -> dict[str, list[str]]:
        """Termes (mots) les plus discriminants par classe : rend le modèle interprétable."""
        union: FeatureUnion = self.pipeline.named_steps["features"]
        vocab = union.transformer_list[0][1].get_feature_names_out()
        coefs = self.pipeline.named_steps["clf"].coef_[:, : len(vocab)]
        if coefs.shape[0] == 1:  # binaire : une seule ligne de coefficients
            coefs = np.vstack([-coefs[0], coefs[0]])
        return {cls: [vocab[i] for i in np.argsort(coefs[k])[::-1][:n]] for k, cls in enumerate(self.classes_)}


# --------------------------------------------------------------------------- #
# 3. Découverte de thèmes (non supervisé)
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class TopicResult:
    topics: pd.DataFrame  # thème, mots principaux, nombre de documents
    assignments: pd.DataFrame  # texte, thème, poids


@timed
def discover_topics(
    texts: Sequence[str], n_topics: int = 5, n_words: int = 8, languages: tuple[str, ...] = ("fr", "en")
) -> TopicResult:
    docs = [str(t) for t in texts if isinstance(t, str) and t.strip()]
    if len(docs) < max(n_topics * 2, 6):
        raise ModelingError(f"Pas assez de textes ({len(docs)}) pour {n_topics} thèmes.")
    token_pattern = r"(?u)\b[^\W\d_]{3,}\b"
    # Les mots vides passent par la même tokenisation que les textes (cohérence exigée par scikit-learn).
    stop = sorted({tok for lang in languages for w in get_stopwords(lang) for tok in re.findall(token_pattern, fold(w))})
    vectorizer = TfidfVectorizer(
        preprocessor=fold,
        stop_words=stop,
        token_pattern=token_pattern,
        min_df=2 if len(docs) >= 30 else 1,
        max_df=0.9,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X = vectorizer.fit_transform(docs)
    if X.shape[1] < n_topics:
        raise ModelingError("Vocabulaire trop pauvre pour ce nombre de thèmes.")
    nmf = NMF(n_components=n_topics, init="nndsvda", random_state=RANDOM_STATE, max_iter=600)
    W = nmf.fit_transform(X)
    vocab = vectorizer.get_feature_names_out()
    assigned = W.argmax(axis=1)
    topics = pd.DataFrame(
        {
            "thème": [f"Thème {k + 1}" for k in range(n_topics)],
            "mots_principaux": [", ".join(vocab[i] for i in comp.argsort()[::-1][:n_words]) for comp in nmf.components_],
            "documents": [int((assigned == k).sum()) for k in range(n_topics)],
        }
    )
    strength = W.max(axis=1) / np.clip(W.sum(axis=1), 1e-12, None)
    assignments = pd.DataFrame({"texte": docs, "thème": [f"Thème {k + 1}" for k in assigned], "poids": strength.round(2)})
    return TopicResult(topics=topics, assignments=assignments)
