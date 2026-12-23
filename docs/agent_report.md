# Part E - Care Agent

## Rule Table

| Perceived condition | Tools called |
| --- | --- |
| Valid order ID, any message | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` |
| Policy-question keywords | `search_policy` |
| Valid order ID plus policy question | Order tools followed by `search_policy` |
| Lateness or compensation with a remembered order ID | Order tools for the remembered order |
| Malformed order ID | No tool |
| Empty or whitespace-only message | No tool |
| Well-formed missing order ID | `get_order_details` exactly once, then refusal |

## Validation Scenarios

### Empty Message

Input: whitespace only.

Response: politely asks the customer to enter a message.

Trace: one `refuse` entry. No tool is called.

### Malformed Order ID

Input: `ORD00026`.

Response: the agent says that the ID is malformed and requires exactly six digits.

Trace: one `refuse` entry. No tool is called.

### Missing Well-Formed Order ID

Input: `What is the status of ORD999999?`.

Response: politely says the order was not found.

Trace: exactly one `get_order_details` action. `check_delay_compensation`,
`predict_refund_risk`, and `search_policy` are not called.

## Worked Order Scenario

### ORD001627

- Promised ETA: 33 minutes
- Actual delivery: 57 minutes
- Delay: 24 minutes
- P01 compensation: INR 0
- Refund-risk probability: `0.574743`
- Threshold: `0.4`