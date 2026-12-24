"""Light normalisation of NER output and the top-10 table.

Re-run without the models: python -m src.text.entities
"""
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

TYPES = ("PER", "LOC", "ORG")
PREFIXES = ("وب", "ول", "و", "ب", "ل", "ع")
PLACES = {"لبنان", "بيروت", "طرابلس", "سوريا", "العراق", "ايران", "اسراييل", "الجنوب"}
NOISE = {"الله"}
# Country names that the NER model often tags as ORG.
COUNTRIES = {"لبنان", "سوريا", "العراق", "ايران", "اسراييل", "اليابان", "البحرين", "تركيا"}


def normalise(name: str) -> str:
    """Strip '#' and an attached Arabic preposition from known place names."""
    name = name.replace("#", "").strip()
    for prefix in PREFIXES:
        if name.startswith(prefix) and name[len(prefix):] in PLACES:
            return name[len(prefix):]
    return name


def fix_type(kind: str, name: str) -> str:
    """Return LOC for a country name, otherwise keep the model's type."""
    return "LOC" if normalise(name) in COUNTRIES else kind


def drop_preposition(entities: list[dict], original: str) -> list[dict]:
    """Remove false 'علي' persons created when cleaning turns the preposition 'على' into 'علي'.

    At most as many are kept as the raw comment spells with a final ya.
    """
    plain = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", str(original))
    if "على" not in plain:
        return entities
    allowed = len(re.findall(r"(?<!\w)علي(?!\w)", plain))
    kept = []
    for entity in entities:
        if entity["type"] == "PER" and entity["text"] == "علي":
            if allowed == 0:
                continue
            allowed -= 1
        kept.append(entity)
    return kept


def top_entities(table: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    """Return the most frequent entities per type from a results table."""
    counts: Counter = Counter()
    for cell in table["entities"]:
        for entity in json.loads(cell):
            name = normalise(entity["text"])
            if len(name) > 1 and name not in NOISE:
                counts[(entity["type"], name)] += 1
    rows = []
    for kind in TYPES:
        ranked = Counter({n: c for (t, n), c in counts.items() if t == kind}).most_common(limit)
        rows += [{"type": kind, "rank": i, "entity": n, "count": c}
                 for i, (n, c) in enumerate(ranked, 1)]
    return pd.DataFrame(rows)


def main() -> None:
    """Rebuild outputs/tables/top_entities.csv from text_results.csv."""
    out = Path(__file__).resolve().parents[2] / "outputs"
    result = top_entities(pd.read_csv(out / "text_results.csv"))
    result.to_csv(out / "tables" / "top_entities.csv", index=False, encoding="utf-8-sig")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
