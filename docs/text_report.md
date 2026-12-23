# Part C - Ticket Text Cleaning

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
| T0545 | I was promised a refund but nothing has come back to my account, very disappointed!!! | `i was promised a refund but nothing has come back to my account very disappointed` | `promis refund come account disappoint` |
| T0161 | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | `got paneer instead of chicken wrong item delivered this is urgent` | `got paneer instead chicken wrong item deliv urgent` |
| T0439 | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | `card was charged and the app says payment pending this is urgent` | `card charg app say payment pend urgent` |
| T0261 | incomplete order delivered, the raita is absent https://help.example.com/t/6474 | `incomplete order delivered the raita is absent` | `incomplet order deliv raita absent` |
| T0033 | order delayed by almost an hour, nobody is updating me, thanks | `order delayed by almost an hour nobody is updating me thanks` | `order delay hour updat thank` |

## Stemming Choice

The implementation chose **Snowball stemming** rather than lemmatization. It is fast,
offline, and deterministic, and it collapses common care-ticket verb variants into
shared routing terms despite being slightly more aggressive than a dictionary lemma.

| Corpus word | Snowball stem | Typical lemmatized form |
| --- | --- | --- |
| `circling` | `circl` | `circle` |
| `delivered` | `deliv` | `deliver` |
| `received` | `receiv` | `receive` |

The three corpus words therefore demonstrate that stemming and lemmatization can
produce different forms: Snowball returns `circl`, `deliv`, and `receiv`, while
lemmas remain the dictionary bases `circle`, `deliver`, and `receive`.

## Bag-of-Words and TF-IDF

- Vocabulary size: `170`
- Bag-of-Words shape: `(900, 170)`
- Bag-of-Words zero cells: `96.13%`
- TF-IDF shape: `(900, 170)`
- TF-IDF zero cells: `96.13%`

## Manual TF-IDF Example

Chosen ticket: `T0545`, with original category `refund_status`.
Chosen term: `refund`.

Preprocessed document:

`promis refund come account disappoint`

Arithmetic:

- Term count in document: `1`
- Total terms in document: `5`
- Term frequency: `1 / 5 = 0.200000`
- Total documents: `900`
- Documents containing `refund`: `129`
- Inverse document frequency: `log(900 / 129) = 1.942582`
- Manual TF-IDF: `0.200000 x 1.942582 = 0.388516`

### Five Highest Manual TF-IDF Terms

| Term | Manual TF-IDF |
| --- | ---: |
| `come` | 0.716704 |
| `promis` | 0.562682 |
| `account` | 0.522548 |
| `disappoint` | 0.507943 |
| `refund` | 0.388516 |

## Class Balance

| Category | Ticket count |
| --- | ---: |
| `app_or_account` | 150 |
| `food_quality` | 150 |
| `late_delivery` | 150 |
| `payment_failure` | 150 |
| `refund_status` | 150 |
| `wrong_or_missing_item` | 150 |
