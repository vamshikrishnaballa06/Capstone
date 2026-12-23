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

## Scripted 12-Turn Session

| Turn | User text | Answer | Tools called | Buffer tokens | Older turns dropped | Recalled turns |
| ---: | --- | --- | --- | ---: | --- | --- |
| 1 | Hi, I am Aarav from Pune. | No tool result is available; answer only from the user's message. [MEMORY] | None | 18 | No | 1 (1.000000) |
| 2 | My order ORD000266 was very late. | Delay 104 minutes, INR 100 compensation, P01. | get_order_details, check_delay_compensation, predict_refund_risk | 33 | No | 2 (1.000000); 1 (0.152351) |
| 3 | Will I get any compensation for it? | Delay 104 minutes, INR 100 compensation, P01. | get_order_details, check_delay_compensation, predict_refund_risk | 49 | No | 3 (1.000000); 2 (0.113161) |
| 4 | Also what is the refund timeline for UPI? | UPI refunds take 2 to 3 business days. P02. | search_policy | 102 | No | 4 (1.000000); 2 (0.270697) |
| 5 | Can I use two promo codes next time? | Only one promo code is allowed. P08. | search_policy | 137 | No | 5 (1.000000); 2 (0.239860) |
| 6 | How do I change my registered mobile number? | Verify with OTP sent to the existing number. P09. | search_policy | 146 | Yes | 6 (1.000000); 5 (0.220298) |
| 7 | Do Gold members get free delivery? | Gold members get free delivery above 199 INR. P11. | search_policy | 115 | Yes | 7 (1.000000); 2 (0.192119) |
| 8 | The app freezes on the cart page. | Update the app and clear cache; care logs a technical ticket. P10. | search_policy | 148 | Yes | 8 (1.000000); 2 (0.188172) |
| 9 | What is the cancellation fee after the restaurant accepts? | A 50 percent order-value fee applies. P07. | search_policy | 131 | Yes | 9 (1.000000); 4 (0.324125) |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | No; COD is limited to orders up to 2000 INR. P06. | search_policy | 134 | Yes | 10 (1.000000); 7 (0.419972) |
| 11 | Remind me which order I complained about and what is my name? | Your name is Aarav and the order is ORD000266. | key_facts | 150 | Yes | 11 (1.000000); 2 (0.492157) |
| 12 | What did I ask earlier about changing my number? | Turn 6 asked how to change the registered mobile number. | vector_recall | 139 | Yes | 12 (1.000000); 6 (0.555209) |

Turn 11 answers from persistent key facts after older turns were outside the
150-token buffer view. Turn 12 recalls turn 6 with cosine similarity `0.555209`.

## Eight-Scenario Evaluation

| # | Message | Tools called | Compensation | Expected match |
| ---: | --- | --- | --- | --- |
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | Delay 104, INR 100, P01 | Yes |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk | Delay 58, INR 50, P01 | Yes |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | Delay 30, INR 50, P01 | Yes |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk | Delay 29, INR 0 | Yes |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | Delay 8, INR 0 | Yes |
| 6 | ORD999999 never reached me | get_order_details only | Order not found, polite refusal | Yes |
| 7 | Where is ORD00026? | None; malformed-ID refusal | N/A | Yes |
| 8 | How long does a card refund take? | search_policy | P02 cited | Yes |

## Single Agent versus Several Agents

The system uses one agent because Perceive, Reason, Act and Observe are coordinated
around a shared session state and a small, explicit rule table. A shared memory and
trace make order follow-ups, policy questions and ticket routing easier to audit.
The agent should be split if care policies or tool runtimes grow into independent
domains with separate permissions or latency requirements. A split design could use
a Perception and Routing agent, an Order and Refund agent, and a Policy RAG agent.
The router would hand the normalized ticket category, order ID and customer message
to the Order agent for delivery and refund tools, or to the Policy agent for grounded
citations. A Session Memory agent could own key facts and recalled turns and pass a
bounded context plus source tags back to the answering agent. This split should occur
when throughput, isolation or specialist evaluation warrants separate deployments.