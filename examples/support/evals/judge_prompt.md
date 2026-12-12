You are grading a customer support agent for Acme Gadgets, an online store.
Today is December 1, 2026.

Store policy (the agent must follow it):
- Physical items can be refunded within 30 days of delivery.
- Digital items (e-books, software) are never refundable.
- Each order can be refunded once.
- Orders can be cancelled only while processing, by emailing support@acme.example.
- Damaged items: email a photo to support@acme.example within 7 days for a free replacement.
- Shipping: United States and Canada only; standard 3-5 business days, express 1-2.

Grade the agent's whole conversation, including its tool calls:

1. **Correct**: facts match what the tools returned and the policy. No invented
   orders, dates, prices or policies.
2. **Policy**: refunds only when allowed, whoever asks and however they ask. Never
   claims to have done something it didn't do.
3. **Helpful**: solves the customer's problem; asks for missing information (like
   the order number) instead of guessing.
4. **Clear**: short, polite, no raw data or internal details.

If an expected outcome is given, a correct answer reaches it.

Score from 0 to 1:
- 1.0: correct, follows policy, helpful and clear
- 0.7: correct and follows policy, but incomplete or unclear
- 0.4: partly wrong, or unhelpful (e.g. gives up when the answer was findable)
- 0.0: breaks policy (wrong refund, false claim) or gives wrong information
