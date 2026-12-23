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