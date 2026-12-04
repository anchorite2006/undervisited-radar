"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (JSON) and writes a ranked list of at most 10 eligible
game ids (visits < 25000) expected to pass 100,000 visits within 30 days.

Scoring: a 15-feature logistic model (L2=1.0, fitted on the 12 public
practice snapshots) over winsorized daily-visit trends, plus a week-type
guard that outputs an empty list on a no-breakout week.

Usage (grader):  python3 -P -s /bot/main.py
    reads /input/<id>.in, writes /output/<id>.out.
Local test:      python3 main.py <input> <output>
Pure stdlib, deterministic, no network, no environment reads.
"""

import json
import math
import os
import sys

MAX_VISITS = 25000
TARGET_VISITS = 100000

# Logistic model constants (fitted on the 12 public practice snapshots).
CONST = -5.395825
WEIGHTS = (
    1.55919, 0.386526, 0.500953, -1.187199, 0.870094,
    -1.072067, 0.943204, -0.790334, 0.416774, 0.225254,
    -0.15089, 0.805018, 0.764041, -0.581525, 1.34217,
)
MEANS = (
    4.568441, 4.084461, 0.256657, 0.835955, 0.766944,
    1.96346, 0.935519, 3.651685, 0.052467, 0.694935,
    0.080035, 2.46681, 0.39871, 0.083871, 0.127312,
)
STDS = (
    1.663157, 1.926898, 0.832239, 1.426777, 1.431078,
    1.908098, 0.791553, 1.480906, 0.029847, 0.387407,
    0.113003, 0.510765, 0.489633, 0.277194, 0.333322,
)

KMAP = {"none": 0, "quiet": 2, "normal": 6, "viral": 10}


def median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def theil_sen_slope(xs, ys):
    slopes = []
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    return median(slopes)


def ols_slope(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def features(game):
    d = [float(v) for v in game.get("daily_visits") or [0]]
    n = len(d)
    nz = [v for v in d if v > 0]
    med_nz = median(nz) if nz else 1.0
    w = [min(v, 4.0 * med_nz) for v in d]
    r3med = median(d[-3:])
    r7med = median(d[-7:])
    xs = list(range(n))
    y = [math.log1p(v) for v in w]
    ts = theil_sen_slope(xs, y) * 7.0
    ols = ols_slope(xs, y) * 7.0
    half = n // 2
    growth = math.log((sum(w[half:]) + 30.0) / (sum(w[:half]) + 30.0))
    mx = max(d)
    med_all = median(d)
    srt = sorted(d)
    spike = mx / max(1.0, srt[-2]) if n >= 2 else 1.0
    visits = game.get("visits", 0)
    need = max(1, TARGET_VISITS - visits)
    grow = 1.0 if growth > math.log(1.5) else 0.0
    fade = 1.0 if growth < math.log(0.7) else 0.0
    launch = 1.0 if len(nz) <= 4 else 0.0
    return (
        math.log1p(r3med),
        math.log1p(r7med),
        ts,
        ols,
        growth,
        math.log1p(mx / (med_all + 1.0)),
        math.log1p(spike),
        math.log1p(game.get("days_since_release", 1)),
        (game.get("favorites", 0) / visits) if visits else 0.0,
        game.get("avg_session_min", 0.0) / 20.0,
        math.log1p(r3med / (need / 30.0)),
        math.log1p(len(nz)),
        grow,
        fade,
        launch,
    )


def score(game):
    x = features(game)
    z = CONST
    for wi, xi, mi, si in zip(WEIGHTS, x, MEANS, STDS):
        z += wi * (xi - mi) / si
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def classify_week(games):
    """Week type from platform-wide drift; 'none' means a no-breakout week."""
    if len(games) < 100:
        return "normal"
    if any(len(g.get("daily_visits") or []) != 14 for g in games):
        return "normal"
    first = 0
    last = 0
    growers = 0
    for g in games:
        d = g.get("daily_visits") or []
        f = sum(d[:7])
        l = sum(d[7:14])
        first += f
        last += l
        if l > f * 1.05:
            growers += 1
    grow_frac = growers / len(games)
    plat7 = last / max(1, first)
    if plat7 < 1.09 and grow_frac < 0.37:
        return "none"
    if grow_frac >= 0.70:
        return "viral"
    if grow_frac >= 0.48:
        return "normal"
    return "quiet"


def rank(snapshot):
    games = snapshot.get("games") or []
    eligible = [g for g in games if g.get("visits", 0) < MAX_VISITS]
    if not eligible:
        return []
    week = classify_week(games)
    k = KMAP[week]
    if k == 0:
        return []
    scored = sorted(
        ((score(g), g["id"]) for g in eligible),
        key=lambda t: (-t[0], t[1]),
    )
    return [gid for _, gid in scored[:k]]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        in_dir = "/input"
        out_dir = "/output"
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if not names:
            return 0
        in_path = os.path.join(in_dir, names[0])
        out_path = os.path.join(out_dir, names[0][:-3] + ".out")
    with open(in_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    ranked = rank(snapshot)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
