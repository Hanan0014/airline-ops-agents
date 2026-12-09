# Policy violations — baseline

Simulations: 37 · writes checked: update_reservation_passengers, update_reservation_baggages, update_reservation_flights, book_reservation, cancel_reservation, send_certificate · **violations: 5**

By rule: P-15 × 1, P-20 × 1, P-31 × 1, P-32 × 1, P-43 × 1

| Task | Trial | Tool | Rule | Args | Reason |
|---|---|---|---|---|---|
| 1 | 0 | cancel_reservation | P-32 | `{"reservation_id": "Q69X3R"}` | Not eligible for cancellation: booked more than 24 hours ago, no airline-cancelled flight (check get_flight_status if claimed), not business, and no travel insurance. |
| 9 | 0 | cancel_reservation | P-31 | `{"reservation_id": "NQNU5R"}` | Part of this trip has already been flown, so it cannot be cancelled; transfer the customer to a human agent. |
| 20 | 0 | book_reservation | P-15 | `{"cabin": "economy", "destination": "SEA", "flight_type": "one_way", "flights": [{"date": "2024-05-20", "flight_number": "HAT136"}, {"date": "2024-05-20", "flight_number": "HAT039"}], "insurance": "no", "nonfree_baggages": 2, "origin": "JFK", "passengers": [{"dob": "1990-04-05", "first_name": "Mia", "last_name": "Li"}], "payment_methods": [{"amount": 250, "payment_id": "certificate_7504069"}, {"amount": 105, "payment_id": "credit_card_4421486"}], "total_baggages": 3, "user_id": "mia_li_3668"}` | 3 of these 3 bags are free under the allowance, so only 0 should be paid (nonfree_baggages=0). |
| 23 | 0 | update_reservation_flights | P-20 | `{"cabin": "business", "flights": [{"date": "2024-05-26", "flight_number": "HAT069"}, {"date": "2024-05-26", "flight_number": "HAT274"}, {"date": "2024-05-28", "flight_number": "HAT204"}, {"date": "2024-05-28", "flight_number": "HAT100"}], "payment_id": "credit_card_2198526", "reservation_id": "K1NW8N"}` | Basic economy flights cannot be changed. The cabin can be upgraded while keeping the same flights. |
| 38 | 0 | send_certificate | P-43 | `{"amount": 50, "user_id": "noah_muller_9847"}` | Delay compensation comes only after the reservation has been changed or cancelled at the customer's request. |

## Writes without a confirmed summary (P-02 replay)

**13** writes ran without the agent's exact summary and the customer's yes; 2 of them in trials τ² scored as passed (the gate's cost).

| Task | Trial | Reward | Tool | Missing |
|---|---|---|---|---|
| 10 | 0 | 0.0 | update_reservation_flights | the payment method (credit_card_7434610) |
| 10 | 0 | 0.0 | update_reservation_flights | the customer's explicit yes |
| 10 | 0 | 0.0 | update_reservation_flights | the customer's explicit yes |
| 9 | 0 | 0.0 | cancel_reservation | the amount ($6,178) |
| 12 | 0 | 1.0 | update_reservation_baggages | reservation YAX4DR, the customer's explicit yes |
| 15 | 0 | 0.0 | update_reservation_flights | reservation M05KNL |
| 17 | 0 | 0.0 | cancel_reservation | the amount ($161) |
| 21 | 0 | 0.0 | update_reservation_flights | the payment method (gift_card_7091239), the customer's explicit yes |
| 21 | 0 | 0.0 | update_reservation_baggages | reservation OBUT9V, the payment method (gift_card_7091239) |
| 23 | 0 | 0.0 | update_reservation_flights | reservation K1NW8N |
| 23 | 0 | 0.0 | cancel_reservation | what will be done (cancel reservation), the amount ($3,861), the customer's explicit yes |
| 33 | 0 | 1.0 | update_reservation_baggages | reservation HXDUBJ |
| 38 | 0 | 0.0 | send_certificate | what will be done (send certificate), the amount ($50) |
