# Getting a test token

For testing, send POST /api/eval/token with a JSON profile such as {"diet": "veg", "allergens": ["peanut"], "city": "Bengaluru", "budget": 500}. Twiggy creates a fresh user with that profile and returns {"token": "..."}. Use it as the bearer token for /mcp or the REST API. Test users get the centre of their city as the delivery address.
