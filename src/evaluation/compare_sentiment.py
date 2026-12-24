"""Compare two specialised sentiment models on the cleaned comments (bonus).

There is no manual gold set, so this measures agreement, not accuracy.
"""
import logging
from pathlib import Path

import pandas as pd

from ..text.model_utils import ensure_loadable

log = logging.getLogger(__name__)

SECOND_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-msa-sentiment"


def cohen_kappa(first: pd.Series, second: pd.Series) -> float:
    """Return Cohen's kappa between two label columns of the same length."""
    observed = (first == second).mean()
    expected = sum((first == label).mean() * (second == label).mean()
                   for label in set(first) | set(second))
    return float((observed - expected) / (1 - expected)) if expected < 1 else 1.0


class SentimentComparison:
    """Runs a second model and compares it with the results in text_results.csv."""

    def __init__(self, model_name: str = SECOND_MODEL, batch_size: int = 16) -> None:
        from transformers import pipeline
        ensure_loadable(model_name)
        self.batch_size = batch_size
        self.model = pipeline("text-classification", model=model_name)

    def run(self, out_dir: Path) -> None:
        """Write predictions, a summary, a confusion table and a chart."""
        base = pd.read_csv(out_dir / "text_results.csv")
        preds = self.model(base["text"].astype(str).tolist(), batch_size=self.batch_size,
                           truncation=True, max_length=512)
        table = base[["comment_id", "text"]].copy()
        table["dialect_model"] = base["sentiment"]
        table["msa_model"] = [p["label"] for p in preds]
        table["msa_score"] = [round(float(p["score"]), 4) for p in preds]
        tables = out_dir / "tables"
        table.to_csv(tables / "model_comparison.csv", index=False, encoding="utf-8-sig")
        pd.crosstab(table["dialect_model"], table["msa_model"]).to_csv(tables / "model_confusion.csv")
        summary = pd.DataFrame([{
            "comments": len(table),
            "agreement": round(float((table["dialect_model"] == table["msa_model"]).mean()), 3),
            "cohen_kappa": round(cohen_kappa(table["dialect_model"], table["msa_model"]), 3),
        }])
        summary.to_csv(tables / "model_comparison_summary.csv", index=False)
        self._plot(table, out_dir / "figures" / "model_comparison.png")
        log.info("Comparison: %s", summary.iloc[0].to_dict())

    @staticmethod
    def _plot(table: pd.DataFrame, path: Path) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        counts = table[["dialect_model", "msa_model"]].apply(pd.Series.value_counts).fillna(0)
        axis = counts.plot.bar(rot=0, title="Sentiment: dialect model vs MSA model")
        axis.set_ylabel("Comments")
        axis.figure.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(axis.figure)
