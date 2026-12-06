# Undervisited Radar

Ranks the games under 25,000 total visits most likely to pass 100,000 visits
within the next 30 days.

The program reads one snapshot (a JSON object with a `games` list) and writes
a ranked list of at most 10 game ids. It fits a 23-feature logistic model
(growth slopes, recency, spike shape, coverage of the visits still needed to
reach 100,000) and first classifies the week with a median log-growth guard:
in a quiet week it re-ranks by the model's probability times the squared
coverage of the remaining gap; in a normal week it takes the top 6, in a
viral week the top 10, and in a week where nothing is breaking out it
returns an empty list.

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty, $500 in USDC.
