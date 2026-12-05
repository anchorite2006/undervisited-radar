import json, math, os, sys

W = [-5.977165, 1.140533, 0.672319, 0.605839, -0.298585, 0.536101,
     -1.448493, -0.610458, -0.572915, 0.401145, 0.315601, -0.198298,
     0.474031, 0.268529, -0.267179, 0.526093, 0.384718, 1.492138,
     1.23969, 0.032775, 0.765704, 0.578813, 0.870619, -0.967155]
M = [4.568441, 4.084461, 0.256657, 0.835955, 0.766944, 1.96346,
     0.935519, 3.651685, 0.052467, 0.694935, 0.080035, 2.46681,
     0.39871, 0.083871, 0.127312, 0.48398, 1.227834, 0.825249,
     0.391398, 0.026237, 8.060291, 0.075006, 1.224977]
S = [1.663157, 1.926898, 0.832239, 1.426777, 1.431078, 1.908098,
     0.791553, 1.480906, 0.029847, 0.387407, 0.113003, 0.510765,
     0.489633, 0.277194, 0.333322, 1.563211, 2.84087, 0.816026,
     0.488063, 0.114137, 1.31499, 0.556701, 2.320452]
K = [0, 2, 6, 10]


def med(a):
    a = sorted(a)
    n = len(a)
    if n == 0:
        return 0.0
    m = n // 2
    return a[m] if n % 2 else (a[m - 1] + a[m]) / 2.0


def ols(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def feats(g):
    d = [float(v) for v in g["daily_visits"]] or [0.0]
    n = len(d)
    nz = sum(1 for v in d if v > 0)
    mdz = med([v for v in d if v > 0]) or 1.0
    w = [min(v, 4 * mdz) for v in d]
    y = [math.log1p(v) for v in w]
    r3 = med(d[-3:])
    r7 = med(d[-7:])
    h = n // 2
    lg = math.log((sum(w[h:]) + 30) / (sum(w[:h]) + 30))
    ts = med([(y[j] - y[i]) / (j - i) for i in range(n) for j in range(i + 1, n)]) or 0.0
    sl = ols(range(n), y)
    sd = sorted(d, reverse=True)
    s2 = sd[1] if n >= 2 and sd[1] > 0 else 1.0
    v = g["visits"]
    x = [0.0] * 23
    x[0] = math.log1p(r3)
    x[1] = math.log1p(r7)
    x[2] = ts * 7
    x[3] = sl * 7
    x[4] = lg
    x[5] = math.log1p(max(d) / (med(d) + 1))
    x[6] = math.log1p(max(d) / s2)
    x[7] = math.log1p(g["days_since_release"])
    x[8] = g["favorites"] / v if v else 0.0
    x[9] = g["avg_session_min"] / 20
    x[10] = math.log1p(r3 / max(1, (100000 - v) / 30))
    x[11] = math.log1p(nz)
    x[12] = 1.0 if lg > math.log(1.5) else 0.0
    x[13] = 1.0 if lg < math.log(0.7) else 0.0
    x[14] = 1.0 if nz <= 4 else 0.0
    x[15] = math.log((r3 + 1) / (r7 + 1))
    x[16] = ols(range(7), y[-7:]) * 7 if n >= 7 else 0.0
    x[17] = math.log1p(d[-1] / (r3 + 1))
    x[18] = 1.0 if d.index(max(d)) >= n - 3 else 0.0
    x[19] = sum(1 for t in d[-3:] if t == 0) / len(d[-3:])
    x[20] = math.log1p(v)
    zi = [i for i, t in enumerate(d) if t > 0]
    x[21] = ols(zi, [y[i] for i in zi]) * 7 if len(zi) >= 3 else 0.0
    early = med(d[:7]) if n >= 7 else med(d)
    x[22] = math.log((r3 + 1) / (early + 1))
    return x


def solve(data):
    games = data.get("games", [])
    if not games:
        return []
    lgs = []
    for g in games:
        d = [float(v) for v in g["daily_visits"]] or [0.0]
        n = len(d)
        h = n // 2
        lgs.append(math.log((sum(d[h:]) + 30) / (sum(d[:h]) + 30)))
    m = med(lgs)
    if m < -0.06:
        k = K[0]
    elif m >= 0.14:
        k = K[3]
    elif m >= 0.03:
        k = K[2]
    else:
        k = K[1]
    if k == 0:
        return []
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        x = feats(g)
        z = W[0]
        for i in range(23):
            z += W[i + 1] * (x[i] - M[i]) / S[i]
        p = 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
        scored.append((-p, g["id"]))
    scored.sort()
    return [gid for _, gid in scored[:k]]


def run(inp, outp):
    with open(inp) as f:
        data = json.load(f)
    with open(outp, "w") as f:
        json.dump({"ranked": solve(data)}, f)


def main():
    if len(sys.argv) >= 3:
        run(sys.argv[1], sys.argv[2])
    else:
        for name in sorted(os.listdir("/input")):
            if name.endswith(".in"):
                run("/input/" + name, "/output/" + name[:-3] + ".out")


if __name__ == "__main__":
    main()
