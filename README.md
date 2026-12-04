# Undervisited Radar

Ranks the Roblox games under 25,000 total visits most likely to pass 100,000
visits within 30 days of a snapshot.

`main.py` (pure-stdlib Python 3.13) reads the snapshot from `/input/<id>.in`
and writes `{"ranked": [...]}` to `/output/<id>.out`. Each eligible game is
scored by a 15-feature logistic model over winsorized daily-visit trends
(Theil-Sen and OLS slopes, growth, spikes, favorites and session length),
then a week-type guard picks how many to list: 10 on a viral week, 6 on a
normal week, 2 on a quiet week, and an empty list on a week where nothing
is expected to break out.

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty, $500 in USDC.
