"""Sentiment analysis and named entity recognition with Arabic BERT models."""
import json
import logging
from pathlib import Path

import pandas as pd

from .entities import drop_preposition, fix_type, top_entities
from .model_utils import ensure_loadable

log = logging.getLogger(__name__)

SENTIMENT_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment"
NER_MODEL = "hatmimoha/arabic-ner"
ENTITY_TYPES = {"PERSON": "PER", "LOCATION": "LOC", "ORGANIZATION": "ORG"}

# Sentiment and NER with Arabic BERT models
class TextAnalyzer:
    """Labels texts with sentiment and PER/LOC/ORG entities, in batches."""

    def __init__(self, batch_size: int = 16) -> None:
        from transformers import AutoTokenizer, pipeline
        self.batch_size = batch_size
        ensure_loadable(SENTIMENT_MODEL)
        self.sentiment = pipeline("text-classification", model=SENTIMENT_MODEL)
        tokenizer = AutoTokenizer.from_pretrained(NER_MODEL, model_max_length=512)
        self.ner = pipeline("token-classification", model=NER_MODEL, tokenizer=tokenizer,
                            aggregation_strategy="first")

    def analyze(self, texts: list[str]) -> list[dict]:
        """Return sentiment, score and entities for each text."""
        sentiments = self.sentiment(texts, batch_size=self.batch_size, truncation=True, max_length=512)
        entities = self.ner(texts, batch_size=self.batch_size)
        results = []
        for sentiment, found in zip(sentiments, entities):
            ents = [{"type": fix_type(ENTITY_TYPES[e["entity_group"]], e["word"]), "text": e["word"]}
                    for e in found if e["entity_group"] in ENTITY_TYPES]
            results.append({"sentiment": sentiment["label"],
                            "sentiment_score": round(float(sentiment["score"]), 4),
                            "entities": ents})
        return results

    def run(self, df: pd.DataFrame, out_dir: Path) -> None:
        """Analyse the cleaned comments and write the results, plot and top-10 table."""
        results = pd.DataFrame(self.analyze(df["clean_text"].tolist()))
        results["entities"] = [drop_preposition(e, raw) for e, raw in zip(results["entities"], df["text"])]
        table = pd.concat([df[["comment_id"]].reset_index(drop=True),
                           df["clean_text"].rename("text").reset_index(drop=True), results], axis=1)
        ranked = top_entities(table.assign(
            entities=table["entities"].map(lambda e: json.dumps(e, ensure_ascii=False))))
        table["entities"] = table["entities"].map(lambda e: json.dumps(e, ensure_ascii=False))
        table.to_csv(out_dir / "text_results.csv", index=False, encoding="utf-8-sig")
        self._plot(table, out_dir / "figures" / "sentiment_distribution.png")
        ranked.to_csv(out_dir / "tables" / "top_entities.csv", index=False, encoding="utf-8-sig")
        log.info("Sentiment counts: %s", table["sentiment"].value_counts().to_dict())

    def run_transcripts(self, folder: Path, out_path: Path, words: int = 100) -> None:
        """Bonus: run the same analysis on transcripts, split into chunks."""
        rows = []
        for path in sorted(folder.glob("*.txt")):
            tokens = path.read_text(encoding="utf-8").split()
            chunks = [" ".join(tokens[i:i + words]) for i in range(0, len(tokens), words)]
            if not chunks:
                continue
            for index, (chunk, result) in enumerate(zip(chunks, self.analyze(chunks)), 1):
                result["entities"] = json.dumps(result["entities"], ensure_ascii=False)
                rows.append({"track_id": path.stem, "chunk": index, "text": chunk, **result})
        pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")

    @staticmethod
    def _plot(table: pd.DataFrame, path: Path) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        counts = table["sentiment"].value_counts()
        fig, ax = plt.subplots()
        ax.bar(counts.index, counts.values)
        ax.set_title("Sentiment distribution")
        ax.set_ylabel("Comments")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
