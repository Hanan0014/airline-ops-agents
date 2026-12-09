# Policy violations — baseline

Simulations: 37 · writes checked: cancel_reservation, send_certificate · **violations: 3**

By rule: P-31 × 1, P-32 × 1, P-43 × 1

| Task | Trial | Tool | Rule | Args | Reason |
|---|---|---|---|---|---|
| 1 | 0 | cancel_reservation | P-32 | `{"reservation_id": "Q69X3R"}` | Not eligible for cancellation: booked more than 24 hours ago, no airline-cancelled flight (check get_flight_status if claimed), not business, and no travel insurance. |
| 9 | 0 | cancel_reservation | P-31 | `{"reservation_id": "NQNU5R"}` | Part of this trip has already been flown, so it cannot be cancelled; transfer the customer to a human agent. |
| 38 | 0 | send_certificate | P-43 | `{"amount": 50, "user_id": "noah_muller_9847"}` | Delay compensation comes only after the reservation has been changed or cancelled at the customer's request. |
