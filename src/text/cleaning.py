"""Text cleaning and Arabic normalisation."""
import logging
import re

import pandas as pd

log = logging.getLogger(__name__)


class TextCleaner:
    """Removes empty, duplicate and emoji-only comments, URLs, and normalises Arabic."""

    URL = re.compile(r"(https?://\S+|www\.\S+)")
    DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
    MENTION = re.compile(r"@\w+")
    NAME_TAG = re.compile(r"^[A-Z][a-z]+(?: [A-Z][a-z]+){1,2}$")
    REPEAT = re.compile(r"([^\d\s])\1{2,}")

    def clean(self, text: str) -> str:
        """Return the cleaned version of one comment."""
        text = str(text).strip()
        if self.NAME_TAG.match(text):  # a comment that only tags a person
            return "[USER]"
        text = self.MENTION.sub("[USER]", self.URL.sub(" ", text))
        text = self.DIACRITICS.sub("", text)
        text = re.sub("[أإآ]", "ا", text).replace("ى", "ي")
        text = self.REPEAT.sub(r"\1\1", text)
        return " ".join(text.split())

    def run(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Clean a comments table and return it with removal statistics."""
        stats = {"input": len(df)}
        df = df.dropna(subset=["text"]).copy()
        df["clean_text"] = df["text"].map(self.clean)
        keep = df["clean_text"].str.replace("[USER]", "", regex=False).map(
            lambda t: any(c.isalnum() for c in t))
        stats["empty_url_or_emoji_only"] = stats["input"] - int(keep.sum())
        df = df[keep]
        before = len(df)
        df = df.drop_duplicates("clean_text")
        stats["duplicates"] = before - len(df)
        stats["output"] = len(df)
        log.info("Cleaning: %s", stats)
        return df, stats
