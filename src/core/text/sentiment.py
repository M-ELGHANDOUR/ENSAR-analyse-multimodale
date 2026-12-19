"""Analyse de sentiment à 5 niveaux : Très positif, Positif, Neutre, Négatif, Critique.

Méthode (100 % hors-ligne, explicable) :
- Français : VADER-FR (lexique ~9 000 entrées, licence MIT) amélioré par
    1. découpage en propositions (la négation « pas » ne déborde plus au-delà d'une virgule),
    2. pondération des propositions après « mais / cependant… » (x1.5, avant x0.5),
    3. traduction d'expressions idiomatiques (« pas terrible », « pas mal », « sans plus »…),
    4. lexique métier service client (lent, bug, bloqué, impeccable, réactif…).
- Anglais : VADER original (Hutto & Gilbert, 2014).
- « Critique » = très négatif OU négatif/neutre contenant un terme d'escalade
  (arnaque, plainte, avocat, inadmissible…) : ce sont les messages à traiter en priorité.

Limites : approche lexicale (ironie, sarcasme et contexte métier fin mal gérés).
Pour aller plus loin, entraîner un modèle supervisé sur vos données étiquetées
(onglet Classification) ou utiliser un Transformer (cf. README).
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache

import pandas as pd
from unidecode import unidecode
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer as EnglishVader

from src.core.text.language import detect_language
from src.core.utils import fold, normalize_unicode


class SentimentLevel(StrEnum):
    CRITIQUE = "Critique"
    NEGATIF = "Négatif"
    NEUTRE = "Neutre"
    POSITIF = "Positif"
    TRES_POSITIF = "Très positif"


LEVEL_ORDER: tuple[SentimentLevel, ...] = (
    SentimentLevel.TRES_POSITIF,
    SentimentLevel.POSITIF,
    SentimentLevel.NEUTRE,
    SentimentLevel.NEGATIF,
    SentimentLevel.CRITIQUE,
)


@dataclass(frozen=True, slots=True)
class Thresholds:
    """Seuils sur le score composé [-1 ; 1] (±0.05 = convention VADER)."""

    very_positive: float = 0.5
    positive: float = 0.05
    negative: float = -0.05
    critical: float = -0.6

    def __post_init__(self) -> None:
        if not (self.critical < self.negative <= self.positive < self.very_positive):
            raise ValueError("Seuils incohérents : critique < négatif ≤ positif < très positif.")


@dataclass(frozen=True, slots=True)
class SentimentResult:
    text: str
    language: str
    score: float
    level: SentimentLevel
    reason: str
    escalation_terms: tuple[str, ...] = ()


# --------------------------------------------------------------------------- #
# Ressources linguistiques
# --------------------------------------------------------------------------- #
# Valences sur l'échelle VADER [-4 ; +4]. Clés sans accents (VADER-FR plie les accents).
FR_DOMAIN_LEXICON: dict[str, float] = {
    # positif
    "rapide": 1.5,
    "rapidement": 1.3,
    "efficace": 1.9,
    "efficacement": 1.6,
    "impeccable": 2.6,
    "parfait": 2.6,
    "parfaite": 2.6,
    "parfaitement": 2.2,
    "top": 2.0,
    "nickel": 2.2,
    "intuitif": 1.6,
    "intuitive": 1.6,
    "fluide": 1.5,
    "pratique": 1.2,
    "clair": 1.1,
    "claire": 1.1,
    "reactif": 1.9,
    "reactive": 1.9,
    "reactivite": 1.8,
    "professionnel": 1.5,
    "professionnelle": 1.5,
    "ravi": 2.6,
    "ravie": 2.6,
    "satisfait": 1.9,
    "satisfaite": 1.9,
    "genial": 2.6,
    "geniale": 2.6,
    "excellent": 2.9,
    "excellente": 2.9,
    "bravo": 2.3,
    "correct": 0.7,
    "correcte": 0.7,
    "fiable": 1.6,
    "utile": 1.5,
    "recommande": 1.9,
    "conseille": 1.4,
    "agreable": 1.8,
    "aimable": 1.8,
    "serviable": 1.9,
    "facile": 1.3,
    "simple": 0.8,
    "resolu": 1.4,
    "regle": 1.0,
    "merci": 1.2,
    "super": 2.2,
    "satisfaisant": 1.4,
    "satisfaisante": 1.4,
    # verbes de demande : neutres dans un contexte de service client
    "souhaite": 0.0,
    "souhaiterais": 0.0,
    "souhaitons": 0.0,
    "desire": 0.0,
    "desirerais": 0.0,
    # signaux d'attrition
    "resilier": -0.8,
    "resiliation": -0.8,
    "desabonner": -0.8,
    # faux-amis issus de la traduction automatique du lexique anglais (prize, fresh, sure, exactly…)
    # et formules de politesse : neutres dans un message client
    "prix": 0.0,
    "frais": 0.0,
    "sur": 0.0,
    "exactement": 0.0,
    "obtenir": 0.0,
    "augmente": 0.0,
    "juste": 0.0,
    "avance": 0.0,
    "charge": 0.0,
    "interet": 0.5,
    "libre": 0.5,
    "garantie": 0.3,
    "partager": 0.3,
    "plait": 0.0,
    "svp": 0.0,
    "ok": 0.5,
    "attendre": -0.3,
    "importer": 0.0,
    # négatif
    "lent": -1.6,
    "lente": -1.6,
    "lenteur": -1.6,
    "lenteurs": -1.6,
    "bug": -1.9,
    "bugs": -1.9,
    "bugue": -1.9,
    "beug": -1.9,
    "plante": -1.3,
    "crash": -2.0,
    "bloque": -1.6,
    "bloquee": -1.6,
    "bloques": -1.6,
    "inadmissible": -3.0,
    "inacceptable": -3.0,
    "scandaleux": -3.0,
    "scandale": -2.9,
    "honteux": -2.9,
    "arnaque": -3.2,
    "escroquerie": -3.3,
    "escrocs": -3.3,
    "decevant": -2.2,
    "decevante": -2.2,
    "decu": -1.9,
    "decue": -1.9,
    "deception": -2.1,
    "nul": -2.3,
    "nulle": -2.3,
    "catastrophique": -3.1,
    "catastrophe": -2.9,
    "horrible": -3.0,
    "mediocre": -2.0,
    "inutilisable": -2.9,
    "incomprehensible": -2.0,
    "complique": -1.2,
    "compliquee": -1.2,
    "casse": -1.8,
    "cassee": -1.8,
    "abime": -1.8,
    "abimee": -1.8,
    "defectueux": -2.3,
    "defectueuse": -2.3,
    "erreur": -1.2,
    "erreurs": -1.2,
    "panne": -1.9,
    "retard": -1.5,
    "retards": -1.5,
    "impossible": -1.5,
    "probleme": -1.3,
    "problemes": -1.3,
    "souci": -1.0,
    "soucis": -1.0,
    "insatisfait": -2.1,
    "insatisfaite": -2.1,
    "mecontent": -2.3,
    "mecontente": -2.3,
    "furieux": -3.0,
    "furieuse": -3.0,
    "enerve": -2.0,
    "agace": -1.7,
    "frustrant": -2.0,
    "echoue": -1.8,
    "ignore": -1.6,
    "ignores": -1.6,
    "moyen": -0.7,
    "bof": -0.9,
    "cher": -0.8,
    "chere": -0.8,
    "trompeur": -2.4,
    "mensonge": -2.4,
    "vol": -2.4,
    "voleurs": -3.0,
    "pire": -2.6,
    "lamentable": -3.0,
    "pathetique": -2.8,
}

# Expressions françaises dont le sens n'est pas la somme des mots.
FR_IDIOMS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(p, re.IGNORECASE), r)
    for p, r in (
        (r"\bpas\s+mal\s+de\b", "beaucoup de"),
        (r"\bpas\s+terrible\b", "médiocre"),
        (r"\bpas\s+(?:si\s+|trop\s+|très\s+)?mal(?:\s+du\s+tout)?\b", "satisfaisant"),
        (r"\bsans\s+plus\b", "moyen"),
        (r"\bpas\s+top\b", "décevant"),
        (r"\brien\s+à\s+(?:re)?dire\b", "parfait"),
        (r"\bfait\s+le\s+(?:job|travail|taf)\b", "correct"),
        (r"\b(?:ne\s+|n')?(?:fonctionne|marche)\s+(?:pas|plus)\b", "est en panne"),
        (r"\b(?:ne\s+|n')?passe\s+pas\b", "échoue"),
        (r"\b(?:plus\s+jamais|jamais\s+plus)\b", "déçu"),
        (r"\btoujours\s+(?:pas|rien)\b", "toujours bloqué"),
        (r"\bsans\s+(?:prévenir|préavis|explication|justification)\b", "décevant"),
        (r"\b(?:pas|aucune?|jamais)\s+(?:de\s+|d')?(?:réponse|retour|nouvelles?)\b", "ignoré"),
        (r"\b(le|la|les|de|du|des|en|au|aux)\s+plus\b", r"\1 davantage"),
    )
)

_FR_CONTRAST = r"mais|cependant|pourtant|toutefois|néanmoins|neanmoins|par contre|en revanche|sauf que"
_CLAUSE_SPLIT_RE = re.compile(rf"(?<=[,;:.!?…])\s+|\s+(?=(?:{_FR_CONTRAST})\b)", re.IGNORECASE)
_CONTRAST_START_RE = re.compile(rf"^(?:{_FR_CONTRAST})\b[\s,]*", re.IGNORECASE)

ESCALATION_TERMS: dict[str, tuple[str, ...]] = {
    "fr": (
        "arnaque*",
        "escroc*",
        "plainte",
        "porter plainte",
        "avocat*",
        "tribunal",
        "justice",
        "scandal*",
        "inadmissible",
        "inacceptable",
        "honte*",
        "plus jamais",
        "jamais plus",
        "urgent*",
        "mise en demeure",
        "ufc",
        "dgccrf",
        "danger*",
        "voleur*",
        "menace*",
        "harcel*",
        "rembourse* immediatement",
        "remboursez",
        "signaler",
        "fraude*",
        "pire",
    ),
    "en": (
        "scam*",
        "fraud*",
        "lawyer*",
        "lawsuit",
        "sue",
        "unacceptable",
        "outrageous",
        "disgrace*",
        "never again",
        "urgent*",
        "danger*",
        "report you",
        "refund now",
        "worst",
        "thie*",
    ),
}


def _term_pattern(term: str) -> re.Pattern[str]:
    """`*` = suffixe quelconque (« rembours* » couvre rembourser, remboursement…)."""
    t = fold(term).strip()
    body = r"\w*".join(re.escape(part) for part in t.split("*"))
    body = re.sub(r"(\\ )+", r"\\s+", body)  # espaces souples dans les expressions
    end = "" if t.endswith("*") else r"\b"
    return re.compile(rf"\b{body}{end}", re.IGNORECASE)


@lru_cache(maxsize=4)
def _escalation_patterns(lang: str) -> tuple[tuple[str, re.Pattern[str]], ...]:
    return tuple((t.replace("*", "…"), _term_pattern(t)) for t in ESCALATION_TERMS.get(lang, ()))


def find_escalation_terms(text: str, lang: str) -> tuple[str, ...]:
    folded = fold(text)
    return tuple(t for t, p in _escalation_patterns(lang) if p.search(folded))


# --------------------------------------------------------------------------- #
# Moteurs par langue (Strategy)
# --------------------------------------------------------------------------- #
class FrenchSentimentModel:
    """VADER-FR + propositions + idiomes + lexique métier."""

    def __init__(self) -> None:
        # Import local : module propre au français. Son import déclenche un avertissement de fuzzywuzzy
        # (recherche floue que nous n'utilisons pas) : on le masque.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from vaderSentiment_fr.vaderSentiment import SentimentIntensityAnalyzer as FrenchVader

        self._sia = FrenchVader()
        self._sia.lexicon.update({unidecode(k): v for k, v in FR_DOMAIN_LEXICON.items()})

    @staticmethod
    def apply_idioms(text: str) -> str:
        for pattern, repl in FR_IDIOMS:
            text = pattern.sub(repl, text)
        return text

    @staticmethod
    def clauses(text: str) -> list[tuple[str, float]]:
        """Propositions et poids (après un connecteur d'opposition : x1.5, avant : x0.5)."""
        parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(text) if p and p.strip()]
        weighted: list[tuple[str, float]] = []
        for part in parts:
            if _CONTRAST_START_RE.match(part):
                weighted = [(c, w * 0.5) for c, w in weighted]
                weighted.append((_CONTRAST_START_RE.sub("", part), 1.5))
            else:
                weighted.append((part, 1.0))
        return weighted

    QUESTION_POSITIVE_DAMPING = 0.5

    def _clause_score(self, clause: str) -> float:
        score = self._sia.polarity_scores(clause)["compound"]
        # Une question est d'abord une demande d'information : on atténue la positivité lexicale
        # (« C'est quoi exactement l'option Sérénité ? »), pas la négativité (« Pourquoi aucune réponse ? »).
        if clause.rstrip().endswith("?") and score > 0:
            score *= self.QUESTION_POSITIVE_DAMPING
        return score

    def score(self, text: str) -> float:
        prepared = self.apply_idioms(normalize_unicode(text))
        scored = [(self._clause_score(c), w) for c, w in self.clauses(prepared)]
        informative = [(s, w) for s, w in scored if s != 0]
        if not informative:
            return 0.0
        return round(sum(s * w for s, w in informative) / sum(w for _, w in informative), 4)


class EnglishSentimentModel:
    def __init__(self) -> None:
        self._sia = EnglishVader()

    def score(self, text: str) -> float:
        return round(self._sia.polarity_scores(normalize_unicode(text))["compound"], 4)


@lru_cache(maxsize=2)
def _model(lang: str) -> FrenchSentimentModel | EnglishSentimentModel:
    return FrenchSentimentModel() if lang == "fr" else EnglishSentimentModel()


# --------------------------------------------------------------------------- #
# Interface publique
# --------------------------------------------------------------------------- #
class SentimentAnalyzer:
    def __init__(self, thresholds: Thresholds | None = None, default_language: str = "fr") -> None:
        self.thresholds = thresholds or Thresholds()
        self.default_language = default_language

    def level_from_score(self, score: float, escalation: tuple[str, ...] = ()) -> tuple[SentimentLevel, str]:
        t = self.thresholds
        if score <= t.critical:
            return SentimentLevel.CRITIQUE, f"Score très négatif (≤ {t.critical})"
        if escalation and score < t.positive:
            return SentimentLevel.CRITIQUE, "Terme(s) d'escalade : " + ", ".join(escalation)
        if score <= t.negative:
            return SentimentLevel.NEGATIF, f"Score négatif (≤ {t.negative})"
        if score >= t.very_positive:
            return SentimentLevel.TRES_POSITIF, f"Score très positif (≥ {t.very_positive})"
        if score >= t.positive:
            return SentimentLevel.POSITIF, f"Score positif (≥ {t.positive})"
        return SentimentLevel.NEUTRE, "Aucune polarité marquée"

    def analyze(self, text: str, language: str = "auto") -> SentimentResult:
        text = text or ""
        lang = detect_language(text, default=self.default_language) if language == "auto" else language
        if lang not in {"fr", "en"}:
            lang = self.default_language
        if not text.strip():
            return SentimentResult(text, lang, 0.0, SentimentLevel.NEUTRE, "Texte vide")
        score = _model(lang).score(text)
        escalation = find_escalation_terms(text, lang)
        level, reason = self.level_from_score(score, escalation)
        return SentimentResult(text, lang, score, level, reason, escalation)

    def analyze_many(self, texts: list[str], language: str = "auto") -> pd.DataFrame:
        results = [self.analyze(str(t) if pd.notna(t) else "", language) for t in texts]
        return pd.DataFrame(
            {
                "texte": [r.text for r in results],
                "langue": [r.language for r in results],
                "score": [r.score for r in results],
                "sentiment": pd.Categorical(
                    [r.level.value for r in results], categories=[lv.value for lv in LEVEL_ORDER], ordered=True
                ),
                "raison": [r.reason for r in results],
            }
        )
