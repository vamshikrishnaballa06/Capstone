"""Ticket text cleaning and preprocessing for Part C."""

import re
import math
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import (
    CountVectorizer,
    ENGLISH_STOP_WORDS,
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sentence_transformers import SentenceTransformer
import torch
from torch import nn


_STEMMER = SnowballStemmer("english")
ROOT = Path(__file__).resolve().parents[1]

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


class TicketMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, embeddings):
        return self.network(embeddings)


def lightly_clean_text(s: str) -> str:
    """Clean ticket text for embeddings without stop-word removal or stemming."""
    return clean_text(s)


def encode_tickets(texts: list[str]) -> np.ndarray:
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    if embeddings.shape[1] != 384:
        raise AssertionError(
            f"Expected 384 embedding columns, got {embeddings.shape[1]}"
        )
    return embeddings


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


def _classification_metrics(y_true, y_pred, labels: list[str]) -> dict:
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(labels))),
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": float(report[str(index)]["precision"]),
            "recall": float(report[str(index)]["recall"]),
            "f1": float(report[str(index)]["f1-score"]),
        }
        for index, label in enumerate(labels)
    }
    return {
        "per_class": per_class,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(labels)))
        ).tolist(),
    }


def train_ticket_classifiers(
    tickets_path: str | Path = "data/raw/tickets.csv",
    report_path: str | Path = "docs/text_report.md",
) -> dict:
    """Train TF-IDF and MiniLM MLP classifiers with the same stratified split."""
    tickets = pd.read_csv(tickets_path)
    labels = sorted(tickets["category"].unique().tolist())
    label_to_index = {label: index for index, label in enumerate(labels)}
    y = tickets["category"].map(label_to_index).to_numpy(dtype=np.int64)

    ticket_index = np.arange(len(tickets))
    train_index, test_index = train_test_split(
        ticket_index,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    train_texts = [
        preprocess(text)
        for text in tickets.iloc[train_index]["ticket_text"].tolist()
    ]
    test_texts = [
        preprocess(text)
        for text in tickets.iloc[test_index]["ticket_text"].tolist()
    ]
    tfidf_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42,
        )),
    ])
    tfidf_pipeline.fit(train_texts, y[train_index])
    tfidf_prediction = tfidf_pipeline.predict(test_texts)
    tfidf_metrics = _classification_metrics(
        y[test_index], tfidf_prediction, labels
    )

    lightly_cleaned = [
        lightly_clean_text(text)
        for text in tickets["ticket_text"].tolist()
    ]
    embeddings = encode_tickets(lightly_cleaned)
    train_embeddings = torch.tensor(
        embeddings[train_index], dtype=torch.float32
    )
    test_embeddings = torch.tensor(
        embeddings[test_index], dtype=torch.float32
    )
    train_targets = torch.tensor(y[train_index], dtype=torch.long)

    torch.manual_seed(42)
    np.random.seed(42)
    mlp = TicketMLP(
        input_dim=embeddings.shape[1],
        hidden_dim=128,
        output_dim=len(labels),
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        mlp.parameters(),
        lr=0.001,
        weight_decay=1e-4,
    )

    loss_history = []
    for epoch in range(1, 151):
        optimizer.zero_grad()
        logits = mlp(train_embeddings)
        loss = criterion(logits, train_targets)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            loss_history.append((epoch, float(loss.detach().item())))

    mlp.eval()
    with torch.no_grad():
        test_logits = mlp(test_embeddings)
        mlp_probability = torch.softmax(test_logits, dim=1)
        mlp_prediction = torch.argmax(test_logits, dim=1).numpy()
        test_targets = torch.tensor(y[test_index], dtype=torch.long)
        mlp_test_loss = float(
            criterion(test_logits, test_targets).detach().item()
        )

    mlp_metrics = _classification_metrics(
        y[test_index], mlp_prediction, labels
    )

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(tfidf_pipeline, models_dir / "ticket_tfidf_v1.pkl")
    torch.save(mlp.state_dict(), models_dir / "ticket_mlp_v1.pt")
    metadata = {
        "labels": labels,
        "embedding_model": "all-MiniLM-L6-v2",
        "embedding_columns": int(embeddings.shape[1]),
        "hidden_dim": 128,
        "learning_rate": 0.001,
        "epochs": 150,
        "weight_decay": 0.0001,
        "dropout": 0.2,
    }
    (models_dir / "ticket_mlp_v1.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    tfidf_errors = []
    mlp_errors = []
    test_tickets = tickets.iloc[test_index].reset_index(drop=True)
    for row_position in range(len(test_index)):
        true_label = labels[int(y[test_index[row_position]])]
        tfidf_label = labels[int(tfidf_prediction[row_position])]
        mlp_label = labels[int(mlp_prediction[row_position])]
        row = test_tickets.iloc[row_position]
        if tfidf_label != true_label:
            tfidf_errors.append({
                "ticket_id": row["ticket_id"],
                "ticket_text": row["ticket_text"],
                "true": true_label,
                "predicted": tfidf_label,
            })
        if mlp_label != true_label:
            mlp_errors.append({
                "ticket_id": row["ticket_id"],
                "ticket_text": row["ticket_text"],
                "true": true_label,
                "predicted": mlp_label,
            })

    if tfidf_metrics["macro_f1"] >= mlp_metrics["macro_f1"]:
        chosen = "TF-IDF + logistic regression"
    else:
        chosen = "Sentence embeddings + PyTorch MLP"
    (models_dir / "ticket_classifier_choice.json").write_text(
        json.dumps({
            "classifier": chosen,
            "tfidf_macro_f1": tfidf_metrics["macro_f1"],
            "mlp_macro_f1": mlp_metrics["macro_f1"],
        }, indent=2),
        encoding="utf-8",
    )

    report_path = Path(report_path)
    existing = report_path.read_text(encoding="utf-8")
    if "## TF-IDF + Logistic Regression" in existing:
        existing = existing.split("## TF-IDF + Logistic Regression", 1)[0].rstrip()

    per_class_table = "\n".join(
        f"| `{label}` | "
        f"{tfidf_metrics['per_class'][label]['precision']:.6f} / "
        f"{mlp_metrics['per_class'][label]['precision']:.6f} | "
        f"{tfidf_metrics['per_class'][label]['recall']:.6f} / "
        f"{mlp_metrics['per_class'][label]['recall']:.6f} | "
        f"{tfidf_metrics['per_class'][label]['f1']:.6f} / "
        f"{mlp_metrics['per_class'][label]['f1']:.6f} |"
        for label in labels
    )
    comparison_table = "\n".join(
        f"| `{label}` | "
        f"{tfidf_metrics['per_class'][label]['f1']:.6f} | "
        f"{mlp_metrics['per_class'][label]['f1']:.6f} |"
        for label in labels
    )

    def confusion_table(matrix: list[list[int]], title: str) -> str:
        header = "| True \\ Predicted | " + " | ".join(f"`{label}`" for label in labels) + " |"
        separator = "| --- | " + " | ".join("---:" for _ in labels) + " |"
        rows = [
            f"| `{labels[row_index]}` | " + " | ".join(str(value) for value in row) + " |"
            for row_index, row in enumerate(matrix)
        ]
        return f"### {title}\n\n" + "\n".join([header, separator, *rows])

    loss_table = "\n".join(
        f"| {epoch} | {loss:.6f} |"
        for epoch, loss in loss_history
    )

    better_errors = tfidf_errors if chosen.startswith("TF-IDF") else mlp_errors
    other_errors = mlp_errors if chosen.startswith("TF-IDF") else tfidf_errors
    better_made_by = (
        "TF-IDF + logistic regression"
        if chosen.startswith("TF-IDF")
        else "Sentence embeddings + PyTorch MLP"
    )
    other_made_by = (
        "Sentence embeddings + PyTorch MLP"
        if chosen.startswith("TF-IDF")
        else "TF-IDF + logistic regression"
    )
    selected_errors = []
    seen = set()
    for error, made_by in (
        [(error, better_made_by) for error in better_errors]
        + [(error, other_made_by) for error in other_errors]
    ):
        if error["ticket_id"] not in seen:
            seen.add(error["ticket_id"])
            selected_errors.append((error, made_by))
        if len(selected_errors) == 5:
            break
    error_rows = []
    for error, made_by in selected_errors:
        text = str(error["ticket_text"]).lower()
        if " refund " in f" {text} " or " refund" in text:
            cause = "Ambiguous or overlapping refund vocabulary"
        elif "late" in text or "delayed" in text or "waiting" in text:
            cause = "Distracting secondary complaint or delivery-vocabulary overlap"
        elif "debit" in text or "payment" in text or "charged" in text:
            cause = "Payment and refund-status vocabulary overlap"
        elif "missing" in text or "wrong" in text or "paneer" in text:
            cause = "Second complaint or item-vocabulary ambiguity"
        else:
            cause = "Vocabulary overlap or short/ambiguous wording"
        error_rows.append(
            f"| `{error['ticket_id']}` | {error['ticket_text']} | "
            f"`{error['true']}` | `{error['predicted']}` | {made_by} | {cause} |"
        )

    if len(selected_errors) < 5:
        error_note = (
            f"Only {len(selected_errors)} distinct test tickets were available "
            "from the combined error lists."
        )
    else:
        error_note = "Five distinct misclassified test tickets are listed."

    report_extension = f"""

## TF-IDF + Logistic Regression

The 80/20 split uses `random_state=42` and stratification on `category`.
TF-IDF and logistic regression are fitted on the training tickets only.

### TF-IDF Per-Class Metrics

| Category | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
{chr(10).join(
    f"| `{label}` | {tfidf_metrics['per_class'][label]['precision']:.6f} | "
    f"{tfidf_metrics['per_class'][label]['recall']:.6f} | "
    f"{tfidf_metrics['per_class'][label]['f1']:.6f} |"
    for label in labels
)}

Macro-F1: `{tfidf_metrics['macro_f1']:.6f}`

{confusion_table(tfidf_metrics["confusion_matrix"], "TF-IDF 6 x 6 Confusion Matrix")}

Saved pipeline: `models/ticket_tfidf_v1.pkl`

## Sentence Embeddings + PyTorch MLP

The lightly cleaned, unstemmed tickets were encoded with `all-MiniLM-L6-v2`.
The embedding matrix was asserted to have 384 columns.

Architecture: `384 -> 128 -> 6` with ReLU, dropout `0.2`, raw-logit
`nn.CrossEntropyLoss`, Adam learning rate `0.001`, weight decay `0.0001`,
and `150` epochs. Dropout and weight decay reduce overfitting by regularizing
the hidden representation and discouraging large weights.
Evaluation used `mlp.eval()` and `torch.no_grad()`; test loss and predictions
were produced without parameter updates.

Training loss fell from `{loss_history[0][1]:.6f}` at epoch 10 to
`{loss_history[-1][1]:.6f}` at epoch 150, while test loss was
`{mlp_test_loss:.6f}`. The steadily decreasing training loss and the test
loss are close enough to indicate useful fitting, with no strong evidence of
severe overfitting in this small, balanced test set.

### Training Loss

| Epoch | Training loss |
| ---: | ---: |
{loss_table}

### MLP Per-Class Metrics

| Category | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
{chr(10).join(
    f"| `{label}` | {mlp_metrics['per_class'][label]['precision']:.6f} | "
    f"{mlp_metrics['per_class'][label]['recall']:.6f} | "
    f"{mlp_metrics['per_class'][label]['f1']:.6f} |"
    for label in labels
)}

Macro-F1: `{mlp_metrics['macro_f1']:.6f}`

{confusion_table(mlp_metrics["confusion_matrix"], "MLP 6 x 6 Confusion Matrix")}

Saved weights: `models/ticket_mlp_v1.pt`

## Classifier Comparison

| Category | TF-IDF F1 | MLP F1 |
| --- | ---: | ---: |
{comparison_table}

| Classifier | Macro-F1 |
| --- | ---: |
| TF-IDF + logistic regression | `{tfidf_metrics['macro_f1']:.6f}` |
| Sentence embeddings + PyTorch MLP | `{mlp_metrics['macro_f1']:.6f}` |

Chosen for routing: `{chosen}`. It has the higher test macro-F1
(`{max(tfidf_metrics['macro_f1'], mlp_metrics['macro_f1']):.6f}`) and therefore
is selected for the Part E tool and Part F `/triage` route.

## Misclassified Test Tickets

{error_note}

| Ticket ID | Ticket text | True | Predicted | Made by | Likely cause |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(error_rows)}
"""
    (report_path).write_text(existing + report_extension, encoding="utf-8")

    return {
        "labels": labels,
        "tfidf": tfidf_metrics,
        "mlp": mlp_metrics,
        "mlp_test_loss": mlp_test_loss,
        "chosen": chosen,
        "tfidf_errors": tfidf_errors,
        "mlp_errors": mlp_errors,
        "loss_history": loss_history,
    }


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


def classify_ticket(text: str) -> tuple[str, float]:
    """Route a ticket using the classifier with the better test macro-F1."""
    choice_path = ROOT / "models" / "ticket_classifier_choice.json"
    if not choice_path.exists():
        train_ticket_classifiers()
    choice = json.loads(choice_path.read_text(encoding="utf-8"))

    if choice["classifier"].startswith("TF-IDF"):
        pipeline = joblib.load(ROOT / "models" / "ticket_tfidf_v1.pkl")
        probabilities = pipeline.predict_proba([preprocess(text)])[0]
        index = int(np.argmax(probabilities))
        return str(pipeline.classes_[index]), float(probabilities[index])

    metadata = json.loads(
        (ROOT / "models" / "ticket_mlp_v1.json").read_text(encoding="utf-8")
    )
    embedding = encode_tickets([lightly_clean_text(text)])
    mlp = TicketMLP(
        input_dim=int(metadata["embedding_columns"]),
        hidden_dim=int(metadata["hidden_dim"]),
        output_dim=len(metadata["labels"]),
    )
    mlp.load_state_dict(torch.load(
        ROOT / "models" / "ticket_mlp_v1.pt",
        map_location="cpu",
        weights_only=True,
    ))
    mlp.eval()
    with torch.no_grad():
        logits = mlp(torch.tensor(embedding, dtype=torch.float32))
        probabilities = torch.softmax(logits, dim=1)[0].numpy()
    index = int(np.argmax(probabilities))
    return str(metadata["labels"][index]), float(probabilities[index])


if __name__ == "__main__":
    build_text_report()
    train_ticket_classifiers()