"""Ticket text cleaning and preprocessing for Part C."""

import re
import math
from pathlib import Path

import pandas as pd
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import (
    CountVectorizer,
    ENGLISH_STOP_WORDS,
    TfidfVectorizer,
)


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


def build_bow_tfidf(
    tickets_path: str | Path = "data/raw/tickets.csv",
) -> tuple[list[str], object, object, object]:
    """Build preprocessed corpus matrices and return corpus plus vectorizers."""
    tickets = pd.read_csv(tickets_path)
    corpus = tickets["ticket_text"].map(preprocess).tolist()
    count_vectorizer = CountVectorizer()
    bow_matrix = count_vectorizer.fit_transform(corpus)
    tfidf_vectorizer = TfidfVectorizer()
    tfidf_matrix = tfidf_vectorizer.fit_transform(corpus)
    return corpus, count_vectorizer, bow_matrix, tfidf_matrix


def tfidf_manual(corpus: list[str], doc_index: int, term: str) -> float:
    """Compute plain TF-IDF manually using natural-log IDF."""
    if doc_index < 0 or doc_index >= len(corpus):
        raise IndexError("doc_index is outside the corpus")

    document_terms = corpus[doc_index].split()
    if not document_terms:
        return 0.0

    term = str(term).lower()
    term_frequency = document_terms.count(term) / len(document_terms)
    documents_containing_term = sum(
        1 for document in corpus
        if term in document.lower().split()
    )
    if documents_containing_term == 0:
        return 0.0

    inverse_document_frequency = math.log(
        len(corpus) / documents_containing_term
    )
    return term_frequency * inverse_document_frequency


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
    corpus, count_vectorizer, bow_matrix, tfidf_matrix = build_bow_tfidf(
        tickets_path
    )
    vocab_size = len(count_vectorizer.vocabulary_)
    bow_zero_percent = (
        100.0 * (1.0 - bow_matrix.nnz / (bow_matrix.shape[0] * bow_matrix.shape[1]))
    )
    tfidf_zero_percent = (
        100.0 * (1.0 - tfidf_matrix.nnz / (tfidf_matrix.shape[0] * tfidf_matrix.shape[1]))
    )

    chosen_ticket_id = "T0545"
    chosen_row = tickets.loc[tickets["ticket_id"] == chosen_ticket_id].iloc[0]
    chosen_doc_index = int(tickets.index[tickets["ticket_id"] == chosen_ticket_id][0])
    chosen_term = "refund"
    chosen_terms = corpus[chosen_doc_index].split()
    term_count = chosen_terms.count(chosen_term)
    documents_containing_term = sum(
        1 for document in corpus
        if chosen_term in document.split()
    )
    manual_tfidf = tfidf_manual(corpus, chosen_doc_index, chosen_term)
    manual_tf = term_count / len(chosen_terms)
    manual_idf = math.log(len(corpus) / documents_containing_term)

    top_terms = sorted(
        (
            (term, tfidf_manual(corpus, chosen_doc_index, term))
            for term in set(chosen_terms)
        ),
        key=lambda item: (-item[1], item[0]),
    )[:5]
    top_terms_table = "\n".join(
        f"| `{term}` | {score:.6f} |"
        for term, score in top_terms
    )

    class_counts = tickets["category"].value_counts().sort_index()
    class_count_table = "\n".join(
        f"| `{category}` | {count} |"
        for category, count in class_counts.items()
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

## Bag-of-Words and TF-IDF

- Vocabulary size: `{vocab_size}`
- Bag-of-Words shape: `({bow_matrix.shape[0]}, {bow_matrix.shape[1]})`
- Bag-of-Words zero cells: `{bow_zero_percent:.2f}%`
- TF-IDF shape: `({tfidf_matrix.shape[0]}, {tfidf_matrix.shape[1]})`
- TF-IDF zero cells: `{tfidf_zero_percent:.2f}%`

## Manual TF-IDF Example

Chosen ticket: `{chosen_ticket_id}`, with original category `refund_status`.
Chosen term: `refund`.

Preprocessed document:

`{corpus[chosen_doc_index]}`

Arithmetic:

- Term count in document: `{term_count}`
- Total terms in document: `{len(chosen_terms)}`
- Term frequency: `{term_count} / {len(chosen_terms)} = {manual_tf:.6f}`
- Total documents: `{len(corpus)}`
- Documents containing `refund`: `{documents_containing_term}`
- Inverse document frequency: `log({len(corpus)} / {documents_containing_term}) = {manual_idf:.6f}`
- Manual TF-IDF: `{manual_tf:.6f} x {manual_idf:.6f} = {manual_tfidf:.6f}`

### Five Highest Manual TF-IDF Terms

| Term | Manual TF-IDF |
| --- | ---: |
{top_terms_table}

## Class Balance

| Category | Ticket count |
| --- | ---: |
{class_count_table}
"""
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    return examples


if __name__ == "__main__":
    build_text_report()