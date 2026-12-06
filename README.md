# undervisited-radar

Ranks the Roblox games in a snapshot most likely to pass 100,000 visits
within the 30 days after the snapshot, among games under 25,000 visits.

`main.py` reads one snapshot JSON (`{"snapshot_date": ..., "games": [...]}`)
and writes `{"ranked": [...]}` with at most 10 game ids. It scores each
eligible game with a 23-feature logistic model, detects the week type
(none / quiet / normal / viral) from the platform-wide median log growth,
and takes the top 0 / 2 / 6 / 10 picks; in a quiet week the score is
re-ranked by how much of the daily visits needed to reach 100,000 the
game's recent level already covers.

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty, $500 in USDC.
