"""Tests de la partie CSV."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.core.exceptions import DataLoadError, ModelingError
from src.core.tabular.filters import CategoryIn, DateRange, NumericRange, TextContains, apply_filters
from src.core.tabular.loader import column_kinds, load_csv, sniff_format
from src.core.tabular.modeling import detect_task, train_and_evaluate
from src.core.tabular.outliers import iqr_outliers, robust_zscore
from src.core.tabular.quality import build_quality_report, drop_duplicates, normalize_text_columns, run_cleaning
from src.core.tabular.stats import cramers_v, numeric_summary, top_correlations


def test_sniff_french_excel_export(french_csv_bytes):
    fmt = sniff_format(french_csv_bytes)
    assert fmt.sep == ";"
    assert fmt.decimal == ","
    assert fmt.encoding.lower().replace("-", "") in {"cp1252", "windows1252", "latin1", "iso88591"}


def test_load_infers_types(french_csv_bytes):
    df = load_csv(french_csv_bytes).df
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert df["date"].iloc[0] == pd.Timestamp("2025-02-01")  # jour/mois, pas mois/jour
    assert df["ville"].iloc[0] == "Évry"  # accents correctement décodés (Windows-1252)
    assert df["prix"].iloc[0] == pytest.approx(1234.5)  # espace des milliers + virgule décimale
    assert pd.api.types.is_bool_dtype(df["actif"])
    assert df["code_postal"].iloc[0] == "01000"  # le zéro initial est conservé


def test_load_rejects_empty():
    with pytest.raises(DataLoadError):
        load_csv(b"   ")


def test_quality_report_detects_problems(french_csv_bytes):
    df = load_csv(french_csv_bytes).df
    report = build_quality_report(df)
    messages = " ".join(i.message for i in report.issues)
    assert report.n_duplicates == 1
    assert "dupliqu" in messages
    assert "casse" in messages  # « Paris » vs « paris »
    assert 0 <= report.score <= 100


def test_cleaning_is_traceable(french_csv_bytes):
    df = load_csv(french_csv_bytes).df
    cleaned, log = run_cleaning(df, [drop_duplicates, normalize_text_columns])
    assert len(cleaned) == 4
    assert cleaned["ville"].nunique() == 3  # Évry, Paris, Lyon
    assert any("Doublons" in s for s in log.steps)


def test_filters_combine():
    df = pd.DataFrame(
        {
            "x": [1, 5, 10, np.nan],
            "c": ["a", "b", "a", "a"],
            "d": pd.to_datetime(["2025-01-01"] * 2 + ["2025-06-01"] * 2),
            "t": ["chat", "chien", "Chaton", "oiseau"],
        }
    )
    out = apply_filters(
        df, [NumericRange("x", 0, 9), CategoryIn("c", ("a",)), DateRange("d", date(2025, 1, 1), date(2025, 1, 31))]
    )
    assert out.index.tolist() == [0]
    assert apply_filters(df, [TextContains("t", "chat")]).index.tolist() == [0, 2]


def test_outliers():
    s = pd.Series([10, 11, 12, 11, 10, 12, 100])
    assert iqr_outliers(s).tolist()[-1] is True or bool(iqr_outliers(s).iloc[-1])
    assert abs(robust_zscore(s).iloc[-1]) > 3.5


def test_cramers_v_bounds():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.choice(["x", "y"], 500))
    assert cramers_v(a, a) == pytest.approx(1.0, abs=0.01)
    assert cramers_v(a, pd.Series(rng.choice(["u", "v"], 500))) < 0.1


def test_stats_and_correlations():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=200)})
    df["b"] = df["a"] * 2 + rng.normal(scale=0.1, size=200)
    summary = numeric_summary(df, ["a", "b"])
    assert {"moyenne", "médiane", "asymétrie"} <= set(summary.columns)
    top = top_correlations(df.corr(), df, "pearson")
    assert top.loc[0, "r"] > 0.99 and top.loc[0, "p_value"] < 1e-10


def test_modeling_beats_baseline_on_signal():
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "cat": rng.choice(["a", "b"], n)})
    df["y"] = np.where(df["x1"] + 0.5 * (df["cat"] == "a") > 0.2, "oui", "non")
    rep = train_and_evaluate(df, "y", ["x1", "x2", "cat"], "Régression logistique")
    assert rep.task == "classification"
    assert rep.test_metrics["balanced_accuracy"] > rep.baseline_metrics["balanced_accuracy"] + 0.2
    assert rep.importances.iloc[0]["variable"] == "x1"


def test_modeling_log_target_regression():
    rng = np.random.default_rng(1)
    n = 300
    df = pd.DataFrame({"q": rng.integers(1, 10, n), "p": rng.lognormal(3, 0.5, n)})
    df["montant"] = df["q"] * df["p"]
    rep = train_and_evaluate(df, "montant", ["q", "p"], "Gradient boosting", log_target=True)
    assert rep.task == "regression"
    assert rep.test_metrics["r2"] > 0.8


def test_modeling_needs_enough_rows():
    with pytest.raises(ModelingError):
        train_and_evaluate(pd.DataFrame({"x": range(10), "y": range(10)}), "y", ["x"], "Ridge")


def test_detect_task():
    assert detect_task(pd.Series(["a", "b"] * 20)) == "classification"
    assert detect_task(pd.Series(np.linspace(0, 1, 200))) == "regression"


def test_sample_dataset_loads(samples):
    df = load_csv((samples / "ventes_exemple.csv").read_bytes()).df
    kinds = column_kinds(df)
    assert len(df) == 612
    assert "date_commande" in kinds["datetime"]
    assert "montant" in kinds["numeric"]
