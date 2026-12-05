import json, math, os, sys

# 23-feature logistic, L2=0.5, fit on 12 practice snapshots (in-sample 0.7102).
W = [-5.977165, 1.140533, 0.672319, 0.605839, -0.298585, 0.536101, -1.448493,
     -0.610458, -0.572915, 0.401145, 0.315601, -0.198298, 0.474031, 0.268529,
     -0.267179, 0.526093, 0.384718, 1.492138, 1.23969, 0.032775, 0.765704,
     0.578813, 0.870619, -0.967155]
M = [4.568441, 4.084461, 0.256657, 0.835955, 0.766944, 1.96346, 0.935519,
     3.651685, 0.052467, 0.694935, 0.080035, 2.46681, 0.39871, 0.083871,
     0.127312, 0.48398, 1.227834, 0.825249, 0.391398, 0.026237, 8.060291,
     0.075006, 1.224977]
S = [1.663157, 1.926898, 0.832239, 1.426777, 1.431078, 1.908098, 0.791553,
     1.480906, 0.029847, 0.387407, 0.113003, 0.510765, 0.489633, 0.277194,
     0.333322, 1.563211, 2.84087, 0.816026, 0.488063, 0.114137, 1.31499,
     0.556701, 2.320452]


def med(a):
    a = sorted(a)
    n = len(a)
    if not n:
        return 0.0
    m = n // 2
    return a[m] if n % 2 else (a[m - 1] + a[m]) / 2.0


def ols(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if not den:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def feats(g):
    d = [float(v) for v in g.get("daily_visits") or [0]]
    n = len(d)
    nz = sum(1 for v in d if v > 0)
    pos = [v for v in d if v > 0]
    mnz = med(pos) if pos else 1.0
    w = [min(v, 4 * mnz) for v in d]
    lw = [math.log1p(v) for v in w]
    r3 = med(d[-3:])
    r7 = med(d[-7:])
    sl = [(lw[j] - lw[i]) / (j - i) for i in range(n) for j in range(i + 1, n)]
    ts7 = med(sl) * 7 if sl else 0.0
    o7 = ols(list(range(n)), lw) * 7 if n > 1 else 0.0
    h = n // 2
    lg = math.log((sum(w[h:]) + 30) / (sum(w[:h]) + 30)) if h else 0.0
    mx = max(d)
    srt = sorted(d, reverse=True)
    s2 = srt[1] if n >= 2 and srt[1] > 0 else 1.0
    v = g["visits"]
    fav = g["favorites"] / v if v else 0.0
    early = med(d[:7]) if n >= 7 else med(d)
    # last-7-day OLS slope x7; n>=7 guarantees exactly 7 points
    s7 = ols(range(7), lw[-7:]) * 7 if n >= 7 else 0.0
    xi = [i for i, x in enumerate(d) if x > 0]
    snz = ols(xi, [lw[i] for i in xi]) * 7 if len(xi) >= 3 else 0.0
    return [math.log1p(r3), math.log1p(r7), ts7, o7, lg,
            math.log1p(mx / (med(d) + 1)), math.log1p(mx / s2),
            math.log1p(g["days_since_release"]), fav,
            g["avg_session_min"] / 20.0,
            math.log1p(r3 / max(1, (100000 - v) / 30.0)),
            math.log1p(nz), 1.0 if lg > math.log(1.5) else 0.0,
            1.0 if lg < math.log(0.7) else 0.0, 1.0 if nz <= 4 else 0.0,
            math.log((r3 + 1) / (r7 + 1)), s7,
            math.log1p(d[-1] / (r3 + 1)),
            1.0 if d.index(mx) >= n - 3 else 0.0,
            sum(1 for x in d[-3:] if x == 0) / 3.0, math.log1p(v), snz,
            math.log((r3 + 1) / (early + 1))]


def score(g):
    x = feats(g)
    z = W[0] + sum(W[i + 1] * (x[i] - M[i]) / S[i] for i in range(23))
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def rank(snap):
    games = snap.get("games") or []
    if not games:
        return []
    lgs = []
    for g in games:
        d = [float(v) for v in g.get("daily_visits") or [0]]
        h = len(d) // 2
        lgs.append(math.log((sum(d[h:]) + 30) / (sum(d[:h]) + 30)) if h else 0.0)
    ml = med(lgs)
    k = 0 if ml < -0.06 else 10 if ml >= 0.14 else 6 if ml >= 0.03 else 2
    if not k:
        return []
    ok = [g for g in games if g["visits"] < 25000]
    ok.sort(key=lambda g: (-score(g), g["id"]))
    return [g["id"] for g in ok[:k]]


def run(inp, outp):
    with open(inp, encoding="utf-8") as f:
        snap = json.load(f)
    with open(outp, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": rank(snap)}) + "\n")


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        run(sys.argv[1], sys.argv[2])
    else:
        for name in sorted(os.listdir("/input")):
            if name.endswith(".in"):
                run("/input/" + name, "/output/" + name[:-3] + ".out")
