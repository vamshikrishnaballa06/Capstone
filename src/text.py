"""Ticket text cleaning and preprocessing for Part C."""

import re
from pathlib import Path

import pandas as pd
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


_STEMMER = SnowballStemmer("english")

_WEB_ADDRESS_RE = re.compile(r"https?://\S+", flags=re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]+\b")
_HASHTAG_RE = re.compile(r"(?<!\w)#[A-Za-z0-9_]+\b")
_ORDER_REFERENCE_RE = re.compile(
    r"\border\s*(?:#\s*)?ORD\s*#?\d{6}\b",
    flags=re.IGNORECASE,
)


def _tokenize(s: str) -> list[str]:
    """Apply the required cleaning sequence and return word tokens."""
    if s is None:
        return []
    text = str(s).lower()
    text = _WEB_ADDRESS_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _ORDER_REFERENCE_RE.sub(" ", text)
    text = _HASHTAG_RE.sub(" ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split()


def clean_text(s: str) -> str:
    """Return lower-case words after URL, mention, hashtag, order-ID, punctuation and digit removal."""
    return " ".join(_tokenize(s))


def preprocess(s: str) -> str:
    """Remove English stop words and apply Snowball stemming to cleaned tokens."""
    tokens = _tokenize(s)
    return " ".join(
        _STEMMER.stem(token)
        for token in tokens
        if token not in ENGLISH_STOP_WORDS
    )


def build_text_report(
    tickets_path: str | Path = "data/raw/tickets.csv",
    report_path: str | Path = "docs/text_report.md",
) -> pd.DataFrame:
    """Write five real cleaned/preprocessed ticket examples to the Part C report."""
    tickets = pd.read_csv(tickets_path)
    selected_ids = ["T0545", "T0161", "T0439", "T0261", "T0033"]
    examples = (
        tickets.loc[tickets["ticket_id"].isin(selected_ids), ["ticket_id", "ticket_text"]]
        .set_index("ticket_id")
        .loc[selected_ids]
        .reset_index()
    )
    examples["cleaned_text"] = examples["ticket_text"].map(clean_text)
    examples["preprocessed_text"] = examples["ticket_text"].map(preprocess)

    stem_comparison = [
        ("circling", _STEMMER.stem("circling"), "circle"),
        ("delivered", _STEMMER.stem("delivered"), "deliver"),
        ("received", _STEMMER.stem("received"), "receive"),
    ]
    comparison_table = "\n".join(
        f"| `{word}` | `{stem}` | `{lemma}` |"
        for word, stem, lemma in stem_comparison
    )
    example_table = "\n".join(
        f"| {row.ticket_id} | {row.ticket_text} | `{row.cleaned_text}` | "
        f"`{row.preprocessed_text}` |"
        for row in examples.itertuples(index=False)
    )

    report = f"""# Part C - Ticket Text Cleaning

## Cleaning Sequence

`clean_text(s)` applies the following operations in order:

1. Lowercase the text.
2. Remove web addresses.
3. Remove user mentions and hashtags.
4. Remove order references such as `order #ORD000123`.
5. Remove punctuation and digits.
6. Split and retain alphabetic words.

`preprocess(s)` runs `clean_text(s)` first, removes scikit-learn's English stop words,
and applies Snowball English stemming.

## Original and Cleaned Examples

| Ticket ID | Original ticket | Cleaned form | Cleaned + stop-word removal + stemming |
| --- | --- | --- | --- |
{example_table}

## Stemming Choice

The implementation chose **Snowball stemming** rather than lemmatization. It is fast,
offline, and deterministic, and it collapses common care-ticket verb variants into
shared routing terms despite being slightly more aggressive than a dictionary lemma.

| Corpus word | Snowball stem | Typical lemmatized form |
| --- | --- | --- |
{comparison_table}

The three corpus words therefore demonstrate that stemming and lemmatization can
produce different forms: Snowball returns `circl`, `deliv`, and `receiv`, while
lemmas remain the dictionary bases `circle`, `deliver`, and `receive`.
"""
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    return examples


if __name__ == "__main__":
    build_text_report()