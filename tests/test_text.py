"""Tests de la partie texte."""

from __future__ import annotations

import pandas as pd
import pytest

from src.core.exceptions import ModelingError
from src.core.text.classification import (
    DEFAULT_RULES,
    UNCLASSIFIED,
    KeywordClassifier,
    SupervisedTextClassifier,
    discover_topics,
    rules_from_frame,
    rules_to_frame,
)
from src.core.text.language import detect_language
from src.core.text.preprocessing import CleaningConfig, PreprocessingTrace, TextPreprocessor
from src.core.text.sentiment import SentimentAnalyzer, SentimentLevel, Thresholds
from src.core.text.stats import compute_statistics, ngram_frequencies, split_sentences, word_frequencies

# --------------------------------------------------------------------------- #
# Prétraitement & statistiques
# --------------------------------------------------------------------------- #


def test_preprocessing_handles_elisions_and_negations():
    pre = TextPreprocessor(CleaningConfig(language="fr"))
    tokens = pre.tokens("L'analyse n'est pas terminée : https://exemple.fr 42 fois !")
    assert "analyse" in tokens
    assert "pas" in tokens  # négation conservée par défaut
    assert not any(t.startswith("http") for t in tokens)
    assert "42" not in tokens


def test_preprocessing_trace_and_options():
    trace = PreprocessingTrace()
    pre = TextPreprocessor(CleaningConfig(language="fr", keep_negations=False, stemming=True, strip_accents=True))
    tokens = pre.tokens("Les analyses ne sont pas terminées", trace)
    assert "pas" not in tokens
    assert "analys" in tokens
    assert trace.steps[0][0] == "Tokenisation"


def test_sentence_split_protects_abbreviations():
    assert len(split_sentences("M. Dupont arrive. Il est 10 h ! Super ?")) == 3


def test_statistics():
    st = compute_statistics("Le chat dort. Le chien joue dans le jardin.", "fr")
    assert st.mots == 9 and st.phrases == 2
    assert st.lisibilite is not None and st.lisibilite > 50


def test_frequencies():
    toks = ["data", "science", "data", "science", "data"]
    assert word_frequencies(toks, 1).loc[0, "mot"] == "data"
    assert ngram_frequencies(toks, 2, 1).loc[0, "n-gramme"] == "data science"


def test_language_detection_fallback():
    assert detect_language("Ceci est clairement une phrase écrite en français.") == "fr"
    assert detect_language("ok", default="fr") == "fr"  # trop court : repli


# --------------------------------------------------------------------------- #
# Sentiment : cas qui piégeaient les approches naïves
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Le paiement ne passe pas, c'est inadmissible !", SentimentLevel.CRITIQUE),
        ("Arnaque totale, je porte plainte.", SentimentLevel.CRITIQUE),
        ("Pas terrible, assez décevant.", SentimentLevel.NEGATIF),
        ("Il y a pas mal de bugs.", SentimentLevel.NEGATIF),
        ("Toujours pas de réponse du support.", SentimentLevel.NEGATIF),
        ("Ce n'est pas mal du tout.", SentimentLevel.POSITIF),
        ("C'est correct sans plus.", SentimentLevel.NEUTRE),
        ("Je voudrais un devis pour 3 licences.", SentimentLevel.NEUTRE),
        ("Interface claire et intuitive, bravo à l'équipe.", SentimentLevel.TRES_POSITIF),
        ("Worst service ever, total scam.", SentimentLevel.CRITIQUE),
    ],
)
def test_sentiment_levels(text, expected):
    assert SentimentAnalyzer().analyze(text).level == expected


def test_false_friends_are_neutral():
    # « prix » (prize), « frais » (fresh), « exactement » : faux-amis du lexique traduit.
    res = SentimentAnalyzer().analyze("Pouvez-vous préciser exactement les frais et le prix ?", "fr")
    assert res.level == SentimentLevel.NEUTRE


def test_contrast_weighting():
    res = SentimentAnalyzer().analyze("Très bon produit mais livraison trop lente.", "fr")
    assert res.score < 0  # ce qui suit « mais » pèse davantage


def test_thresholds_validation():
    with pytest.raises(ValueError):
        Thresholds(very_positive=0.1, positive=0.5)


def test_analyze_many_is_ordered_categorical():
    out = SentimentAnalyzer().analyze_many(["Super !", "Nul.", ""])
    assert list(out.columns) == ["texte", "langue", "score", "sentiment", "raison"]
    assert out["sentiment"].cat.ordered


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
def test_keyword_classifier_default_rules():
    clf = KeywordClassifier()
    out = clf.predict(
        [
            "J'ai été prélevé deux fois, je veux un remboursement",
            "Comment utiliser la fonction d'export ?",
            "Le colis est arrivé cassé, je veux le retourner",
            "Phrase sans rapport",
        ]
    )
    assert out["catégorie"].tolist() == ["Paiement", "Compréhension d'outil", "Retour", UNCLASSIFIED]
    assert "rembours*" in out.loc[0, "mots_clés"]


def test_rules_roundtrip():
    rules = rules_from_frame(rules_to_frame(DEFAULT_RULES))
    assert [r.name for r in rules] == [r.name for r in DEFAULT_RULES]


def test_supervised_classifier_on_samples(samples):
    df = pd.read_csv(samples / "commentaires_clients.csv")
    clf = SupervisedTextClassifier()
    report = clf.evaluate(df["commentaire"], df["categorie"])
    assert report.accuracy > report.baseline_accuracy  # mieux qu'un modèle naïf
    pred = clf.predict(["Pourquoi mon compte est-il bloqué ?"])
    assert pred.loc[0, "catégorie_prédite"] in set(df["categorie"])


def test_supervised_requires_two_examples_per_class():
    with pytest.raises(ModelingError):
        SupervisedTextClassifier().evaluate(["a", "b", "c"], ["x", "x", "y"])


def test_topics(samples):
    df = pd.read_csv(samples / "commentaires_clients.csv")
    res = discover_topics(df["commentaire"], 4)
    assert len(res.topics) == 4
    assert res.topics["documents"].sum() == len(df)
