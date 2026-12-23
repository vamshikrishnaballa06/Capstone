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


## TF-IDF + Logistic Regression

The 80/20 split uses `random_state=42` and stratification on `category`.
TF-IDF and logistic regression are fitted on the training tickets only.

### TF-IDF Per-Class Metrics

| Category | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| `app_or_account` | 0.903226 | 0.933333 | 0.918033 |
| `food_quality` | 1.000000 | 0.900000 | 0.947368 |
| `late_delivery` | 0.935484 | 0.966667 | 0.950820 |
| `payment_failure` | 0.937500 | 1.000000 | 0.967742 |
| `refund_status` | 0.964286 | 0.900000 | 0.931034 |
| `wrong_or_missing_item` | 0.935484 | 0.966667 | 0.950820 |

Macro-F1: `0.944303`

### TF-IDF 6 x 6 Confusion Matrix

| True \ Predicted | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `app_or_account` | 28 | 0 | 1 | 1 | 0 | 0 |
| `food_quality` | 1 | 27 | 0 | 0 | 1 | 1 |
| `late_delivery` | 1 | 0 | 29 | 0 | 0 | 0 |
| `payment_failure` | 0 | 0 | 0 | 30 | 0 | 0 |
| `refund_status` | 1 | 0 | 0 | 1 | 27 | 1 |
| `wrong_or_missing_item` | 0 | 0 | 1 | 0 | 0 | 29 |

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

Training loss fell from `1.691134` at epoch 10 to
`0.113283` at epoch 150, while test loss was
`0.106004`. The steadily decreasing training loss and the test
loss are close enough to indicate useful fitting, with no strong evidence of
severe overfitting in this small, balanced test set.

### Training Loss

| Epoch | Training loss |
| ---: | ---: |
| 10 | 1.691134 |
| 20 | 1.523536 |
| 30 | 1.295553 |
| 40 | 1.042742 |
| 50 | 0.789251 |
| 60 | 0.571052 |
| 70 | 0.429041 |
| 80 | 0.322585 |
| 90 | 0.257304 |
| 100 | 0.210375 |
| 110 | 0.182850 |
| 120 | 0.153143 |
| 130 | 0.133901 |
| 140 | 0.117921 |
| 150 | 0.113283 |

### MLP Per-Class Metrics

| Category | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| `app_or_account` | 0.937500 | 1.000000 | 0.967742 |
| `food_quality` | 1.000000 | 0.966667 | 0.983051 |
| `late_delivery` | 1.000000 | 0.966667 | 0.983051 |
| `payment_failure` | 1.000000 | 1.000000 | 1.000000 |
| `refund_status` | 0.965517 | 0.933333 | 0.949153 |
| `wrong_or_missing_item` | 0.967742 | 1.000000 | 0.983607 |

Macro-F1: `0.977767`

### MLP 6 x 6 Confusion Matrix

| True \ Predicted | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `app_or_account` | 30 | 0 | 0 | 0 | 0 | 0 |
| `food_quality` | 0 | 29 | 0 | 0 | 1 | 0 |
| `late_delivery` | 1 | 0 | 29 | 0 | 0 | 0 |
| `payment_failure` | 0 | 0 | 0 | 30 | 0 | 0 |
| `refund_status` | 1 | 0 | 0 | 0 | 28 | 1 |
| `wrong_or_missing_item` | 0 | 0 | 0 | 0 | 0 | 30 |

Saved weights: `models/ticket_mlp_v1.pt`

## Classifier Comparison

| Category | TF-IDF F1 | MLP F1 |
| --- | ---: | ---: |
| `app_or_account` | 0.918033 | 0.967742 |
| `food_quality` | 0.947368 | 0.983051 |
| `late_delivery` | 0.950820 | 0.983051 |
| `payment_failure` | 0.967742 | 1.000000 |
| `refund_status` | 0.931034 | 0.949153 |
| `wrong_or_missing_item` | 0.950820 | 0.983607 |

| Classifier | Macro-F1 |
| --- | ---: |
| TF-IDF + logistic regression | `0.944303` |
| Sentence embeddings + PyTorch MLP | `0.977767` |

Chosen for routing: `Sentence embeddings + PyTorch MLP`. It has the higher test macro-F1
(`0.977767`) and therefore
is selected for the Part E tool and Part F `/triage` route.

## Misclassified Test Tickets

Five distinct misclassified test tickets are listed.

| Ticket ID | Ticket text | True | Predicted | Made by | Likely cause |
| --- | --- | --- | --- | --- | --- |
| `T0596` | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | `refund_status` | `wrong_or_missing_item` | Sentence embeddings + PyTorch MLP | Second complaint or item-vocabulary ambiguity |
| `T0514` | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | `refund_status` | `app_or_account` | Sentence embeddings + PyTorch MLP | Vocabulary overlap or short/ambiguous wording |
| `T0646` | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | `food_quality` | `refund_status` | Sentence embeddings + PyTorch MLP | Ambiguous or overlapping refund vocabulary |
| `T0091` | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | `late_delivery` | `app_or_account` | Sentence embeddings + PyTorch MLP | Vocabulary overlap or short/ambiguous wording |
| `T0547` | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | `refund_status` | `payment_failure` | TF-IDF + logistic regression | Ambiguous or overlapping refund vocabulary |
