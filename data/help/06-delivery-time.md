# How delivery time is estimated

The delivery estimate is the longest preparation time among the dishes in your cart, plus the travel time from the restaurant to your address, plus {{HANDOFF_MINUTES}} minutes for handing over the food. Travel time uses the straight-line distance multiplied by a road factor of {{ROAD_FACTOR}} at an average rider speed of {{RIDER_SPEED_KMPH}} km/h. The estimate you see is the same one used to filter "arrives in 30 minutes" requests.
