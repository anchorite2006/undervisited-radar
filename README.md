# Undervisited Radar

Ranks the Roblox games in a snapshot most likely to pass 100,000 total visits
within 30 days, among games under 25,000 visits.

A 23-feature logistic model scores each eligible game from its 14-day visit
history, favorites share, and session length; a median week-growth guard
decides how many games to list (0, 2, 6, or 10) for the week's type. Run with
`python3 main.py` (reads `/input/*.in`, writes `/output/*.out`), or
`python3 main.py <input> <output>` for a single case.

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty, $500 in USDC.
