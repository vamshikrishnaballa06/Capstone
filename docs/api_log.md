# Part F - API Request Log

The app was started locally with:

```bash
.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## POST /predict-risk

### Request 1 - valid delayed order

```json
{"order_id":"ORD000266","customer_id":"C0861","order_date":"08-05-2026","order_hour":22,"city":"Bengaluru","city_tier":"Metro","cuisine_category":"North Indian","membership_level":"Gold","payment_mode":"UPI","weather":"Clear","items_count":2,"order_value_inr":406,"delivery_distance_km":2.5,"promised_eta_min":30,"actual_delivery_min":134,"restaurant_rating":3.7,"customer_age":35,"customer_tenure_days":899,"orders_last_90d":15,"avg_order_value_inr":338,"is_high_value_order":false}
```

```json
{"risk_probability":0.737187128208097,"threshold":0.4,"flag":true}
```

Response time: `7698.72 ms`.

### Request 2 - valid second order

```json
{"order_id":"ORD000047","customer_id":"C0536","order_date":"27-04-2026","order_hour":20,"city":"Bengaluru","city_tier":"Metro","cuisine_category":"North Indian","membership_level":"Silver","payment_mode":"UPI","weather":"Clear","items_count":5,"order_value_inr":751,"delivery_distance_km":4.8,"promised_eta_min":41,"actual_delivery_min":99,"restaurant_rating":4.2,"customer_age":27,"customer_tenure_days":431,"orders_last_90d":7,"avg_order_value_inr":746,"is_high_value_order":true}
```

```json
{"risk_probability":0.5716412325653208,"threshold":0.4,"flag":true}
```

Response time: `188.61 ms`.

### Request 3 - invalid missing fields

```json
{"order_id":"ORD000266"}
```

```json
{"detail":[{"type":"missing","loc":["body","customer_id"],"msg":"Field required"},{"type":"missing","loc":["body","order_date"],"msg":"Field required"},{"type":"missing","loc":["body","order_hour"],"msg":"Field required"},{"type":"missing","loc":["body","city"],"msg":"Field required"}]}
```

Response time: `4.61 ms`.

## POST /triage

### Request 1 - valid late-delivery ticket

```json
{"ticket_text":"my order is late"}
```

```json
{"category":"late_delivery","confidence":0.9446675181388855}
```

Response time: `4189.82 ms`.

### Request 2 - valid payment ticket

```json
{"ticket_text":"money debited but order not confirmed"}
```

```json
{"category":"payment_failure","confidence":0.9588726162910461}
```

Response time: `3885.45 ms`.

### Request 3 - invalid whitespace-only ticket

```json
{"ticket_text":" "}
```

```json
{"detail":[{"type":"value_error","loc":["body","ticket_text"],"msg":"Value error, ticket_text must not be blank","input":" "}]}
```

Response time: `13.58 ms`.

## POST /ask

### Request 1 - valid policy question

```json
{"message":"What is the refund timeline for UPI?","session_id":"api-1"}
```

```json
{"answer":"Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]","trace":[{"action":"search_policy","action_input":"What is the refund timeline for UPI?"}]}
```

Response time: `14102.98 ms`.

### Request 2 - valid order follow-up

```json
{"message":"My order ORD000266 was very late.","session_id":"api-2"}
```

```json
{"answer":"{'order_id':'ORD000266','delay_min':104,'amount_inr':100,'policy_id':'P01'} [P01]","trace":[{"action":"get_order_details","action_input":"ORD000266"},{"action":"check_delay_compensation","action_input":"ORD000266"},{"action":"predict_refund_risk","action_input":"ORD000266"}]}
```

Response time: `3750.47 ms`.

### Request 3 - invalid empty message

```json
{"message":"","session_id":"api-1"}
```

```json
{"detail":[{"type":"string_too_short","loc":["body","message"],"msg":"String should have at least 1 character","input":""}]}
```

Response time: `2.79 ms`.

## Batch versus Real-Time Prediction Benchmark

The benchmark used `data/processed/orders_clean.csv` after warm-up.

| Mode | Calls or rows | Total time | Average or per-order time |
| --- | ---: | ---: | ---: |
| Real-time `predict_one` | 100 calls | `14957.800800 ms` average sample total | `149.578008 ms` per call |
| Batch `predict_batch` | 4000 orders | `266817.036500 ms` | `66.704259 ms` per order |

The one-record API is appropriate for a live agent or care-chat message about
a named order, where latency and immediate response matter. Batch mode is better
for a nightly or scheduled list of orders to score proactively, reduce repeated
setup, and persist probabilities and risk flags to one CSV. The batch is about
2.24 times faster per order in this run.
