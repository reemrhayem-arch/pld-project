"""Command line entry point. Example: python -m src.run_pipeline --steps clean text"""
import argparse
import json
import logging
import random
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
STEPS = ["scrape", "clean", "text", "vision", "speech", "transcripts", "compare"]


def record_versions() -> None:
    """Save library versions and model names for reproducibility."""
    from .text.analyzer import NER_MODEL, SENTIMENT_MODEL
    from .vision.detector import YOLO_WEIGHTS
    info = {"sentiment_model": SENTIMENT_MODEL, "ner_model": NER_MODEL, "yolo": YOLO_WEIGHTS,
            "whisper": "faster-whisper small (int8, cpu)", "seed": 42}
    for package in ["transformers", "torch", "ultralytics", "faster-whisper", "apify-client", "pandas"]:
        try:
            info[package] = version(package)
        except PackageNotFoundError:
            info[package] = "not installed"
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def main() -> None:
    """Run the requested steps (default: everything except scraping and speech)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=["clean", "text", "vision", "transcripts"])
    parser.add_argument("--whisper-size", default="small")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    random.seed(42)
    np.random.seed(42)
    for folder in (OUT / "figures", OUT / "tables"):
        folder.mkdir(parents=True, exist_ok=True)

    if "scrape" in args.steps:
        from .scraping.apify_scraper import ApifyScraper
        scraper = ApifyScraper(DATA)
        scraper.scrape_comments()
        scraper.scrape_images()
        scraper.scrape_audio()
    if "clean" in args.steps:
        from .text.cleaning import TextCleaner
        df, stats = TextCleaner().run(pd.read_csv(DATA / "comments.csv"))
        df.to_csv(OUT / "comments_clean.csv", index=False, encoding="utf-8-sig")
        (OUT / "tables" / "cleaning_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if "vision" in args.steps:
        from .vision.detector import ImageAnalyzer
        ImageAnalyzer().run(DATA / "images_all", DATA / "images", OUT)
    if "speech" in args.steps:
        from .speech.transcriber import SpeechTranscriber
        SpeechTranscriber(args.whisper_size).run(DATA / "audio", OUT)
    if {"text", "transcripts"} & set(args.steps):
        from .text.analyzer import TextAnalyzer
        analyzer = TextAnalyzer()
        if "text" in args.steps:
            analyzer.run(pd.read_csv(OUT / "comments_clean.csv"), OUT)
        if "transcripts" in args.steps:
            analyzer.run_transcripts(OUT / "transcripts", OUT / "transcript_results.csv")
    if "compare" in args.steps:
        from .evaluation.compare_sentiment import SentimentComparison
        SentimentComparison().run(OUT)
    record_versions()


if __name__ == "__main__":
    main()
