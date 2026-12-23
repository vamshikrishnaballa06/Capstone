# Part D - Policy Chunking and Retrieval

## Chunk Counts

- Section chunker: `12` chunks, one per policy section `P01` through `P12`.
- Fixed-size chunker: `15` chunks, using exactly 200 characters per slice except
  the final chunk.

## Fixed-Size Boundary Examples

| Chunk | Begin/end behavior | Text |
| --- | --- | --- |
| F001 | Begins at the title and ends mid-sentence after `...promised ETA, the customer receives...` | `When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or` |
| F002 | Begins mid-sentence with `more after...` and ends mid-word `paym` | `more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym` |
| F003 | Begins mid-word with `ent method` and ends mid-sentence at `...order was pl` | `ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl` |

The fixed cuts split a sentence and one word, so the standalone chunks can lose
subject or clause continuity. F002 begins after the 30-minute sentence and also
cuts `payment` to `paym`, while F003 continues `ent method` without the sentence
prefix. F001 also separates the first P01 sentence from the 60-minute sentence,
which makes policy meaning incomplete unless neighboring chunks are used together.

## Embeddings and Cosine Verification

- Section chunk embedding matrix: `12 x 384`
- Fixed-size chunk embedding matrix: `15 x 384`
- Verification: 20 randomly selected vector pairs using seed `42`
- Largest absolute difference between `cosine_sim` and
  `sklearn.metrics.pairwise.cosine_similarity`: `9.281419e-08`
- This is within the required `1e-6` tolerance.

## Retrieval Store

The section-chunk store is saved as plain JSON at
`data/processed/policy_section_store.json`. Every entry contains `chunk_id`,
original `text`, and a 384-value `vector`.

Example query: `How long does a UPI refund take?`

| Rank | Chunk ID | Score |
| ---: | --- | ---: |
| 1 | P02 | 0.716920 |
| 2 | P12 | 0.427742 |
| 3 | P01 | 0.407596 |

## Retrieval Evaluation

| Method | hit@1 count | hit@1 percent | hit@3 count | hit@3 percent |
| --- | ---: | ---: | ---: | ---: |
| Section chunk + semantic retrieval | 10 / 12 | 83.33% | 11 / 12 | 91.67% |
| Fixed-size chunk + semantic retrieval | 12 / 12 | 100.00% | 12 / 12 | 100.00% |
| Keyword baseline | 5 / 12 | 41.67% | 8 / 12 | 66.67% |

The fixed-size hit@1 result uses overlap with the text of the correct policy
section, exactly as specified for fixed chunks.

### Top-1 Results for 12 Labelled Questions

| Question | Correct | Section top-1 | Fixed top-1 | Keyword top-1 |
| --- | --- | --- | --- | --- |
| My food reached after an hour, do I get anything for the wait? | `P01` | `P04` | `F005` | `P04` |
| How long until the money is back in my bank account after cancelling? | `P02` | `P02` | `F003` | `P05` |
| They forgot to include my raita | `P03` | `P03` | `F004` | `P01` |
| The biryani was stone cold and soggy when it arrived | `P04` | `P04` | `F005` | `P04` |
| Amount debited from my UPI but the order did not go through | `P05` | `P05` | `F006` | `P02` |
| Can I pay by cash for a 3000 rupee order? | `P06` | `P06` | `F008` | `P01` |
| I changed my mind right after placing the order, any charge? | `P07` | `P07` | `F009` | `P07` |
| Can I use two coupons together? | `P08` | `P08` | `F010` | `P01` |
| I got a new SIM and need to update my registered number | `P09` | `P09` | `F011` | `P09` |
| The app freezes whenever I open the cart | `P10` | `P10` | `F013` | `P10` |
| Do Gold members pay delivery fee on small orders? | `P11` | `P11` | `F008` | `P11` |
| Nobody solved my issue for three days, who do I talk to? | `P12` | `P03` | `F015` | `P02` |

### Vocabulary Gaps and Semantic Failures

- **Q1, food wait vs P01:** keyword retrieval drifted to P04; semantic retrieval
  also conflated food arrival with food quality, missing P01 at top-1.
- **Q2, cancelling and bank account:** `cancelled` and `money` ranked P05 instead
  of P02 because the query used refund/return language less directly.
- **Q3, raita absent:** exact item wording gives a keyword gap for `missing`, while
  semantic retrieval recognised missing-item intent and selected P03.
- **Q5, UPI debited:** `debit` and `UPI` paraphrased failed-payment meaning, while
  the keyword baseline preferred P02; semantic retrieval selected P05.
- **Q6, 3000 rupee cash:** `cash`/`rupee` did not match the policy phrase
  `Cash on Delivery`, so the keyword baseline selected P01 while semantics found P06.
- **Q8, two coupons:** `coupons` differed from policy vocabulary `promo code`,
  so the keyword baseline selected P01 while semantics found P08.
- **Q12, unresolved for three days:** semantic retrieval did not rank P12 top-1 and
  instead returned P03; the long issue-resolution query lacked enough direct wording
  from P12. The keyword baseline also drifted to P02 due to generic money/refund terms.

### Minimum Retrieval Score

`MIN_SCORE` is `0.27`. It is below the lowest observed correct in-scope top-1
semantic score (`0.276281`) from the 12 labelled questions, giving a small evidence
margin while remaining above clearly unrelated low-confidence results.
Under this threshold, `0` of the 12 in-scope questions are wrongly refused.

## Hallucination Check

| Scope | Query | Correct policy | Top-1 chunk | Top-1 score | Answer behavior |
| --- | --- | --- | --- | ---: | --- |
| In-scope | My food reached after an hour, do I get anything for the wait? | `P01` | `P04` | 0.445999 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] |
| In-scope | How long until the money is back in my bank account after cancelling? | `P02` | `P02` | 0.533959 | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |
| In-scope | They forgot to include my raita | `P03` | `P03` | 0.307988 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] |
| In-scope | The biryani was stone cold and soggy when it arrived | `P04` | `P04` | 0.276282 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] |
| In-scope | Amount debited from my UPI but the order did not go through | `P05` | `P05` | 0.519016 | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05] |
| In-scope | Can I pay by cash for a 3000 rupee order? | `P06` | `P06` | 0.550656 | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] |
| In-scope | I changed my mind right after placing the order, any charge? | `P07` | `P07` | 0.408788 | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] |
| In-scope | Can I use two coupons together? | `P08` | `P08` | 0.424650 | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] |
| In-scope | I got a new SIM and need to update my registered number | `P09` | `P09` | 0.490538 | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] |
| In-scope | The app freezes whenever I open the cart | `P10` | `P10` | 0.530621 | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] |
| In-scope | Do Gold members pay delivery fee on small orders? | `P11` | `P11` | 0.662287 | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] |
| In-scope | Nobody solved my issue for three days, who do I talk to? | `P12` | `P03` | 0.332236 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] |
| Out-of-scope | What is the capital of Australia? | N/A | None | 0.020693 | No policy found for this question. |
| Out-of-scope | Recommend a good laptop under 60000 rupees | N/A | None | 0.138074 | No policy found for this question. |
| Out-of-scope | How do I invest in mutual funds? | N/A | None | 0.046191 | No policy found for this question. |

Of the 12 in-scope questions, `10` return the correct
policy ID as the top retrieved policy chunk. Of the 3 out-of-scope questions,
`3` are correctly refused.

## RAG versus Fine-Tuning

Retrieval is preferable for a frequently changing care-policy handbook because policy
text, thresholds and effective timelines can be updated in one source file and immediately
reindexed. Fine-tuning would require recreating training data and retraining for every
30-minute, 60-minute, fee, refund-window or eligibility change. Retrieval also preserves
source-level citations, so care managers can inspect the exact rule rather than relying
on a model's memorized parameters. It also reduces stale-rule risk and makes rollbacks
operationally simple. A trained model is better for refund-risk prediction in Part B,
because probability estimates depend on learned relationships across order and customer
features rather than a static policy passage. Ticket classification in Part C is also
better served by a trained text model because it must infer a queue from free-form
language rather than retrieve a published rule.
