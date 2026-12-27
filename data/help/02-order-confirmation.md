# Why Genie asks you to confirm

Every order goes through an order card. The card is backed by a confirmation id that is tied to the exact cart you saw (items, quantities, prices, address and delivery estimate). It is valid for {{CONFIRMATION_TTL_MINUTES}} minutes and can be used only once. If you change the cart, or the card expires, the old card stops working and Genie shows a fresh one. This check lives in Twiggy's server code, not in the AI, so no assistant (Genie, Claude, Cursor or any other app) can place an order without your explicit yes.
