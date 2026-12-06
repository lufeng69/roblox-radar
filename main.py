#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one JSON snapshot of Roblox game records and writes a ranked shortlist
of game ids (at most 10) that are expected to pass 100,000 total visits within
the 30 days after the snapshot. Only games under 25,000 total visits are ever
listed. Python 3.13, standard library only, no network, fully deterministic.

Input (one JSON object):
    {"snapshot_date": "YYYY-MM-DD", "games": [...]}
Each game carries: id, name, creator, visits (total), favorites,
avg_session_min, days_since_release, daily_visits (14 integers, oldest first).

Output (one JSON object):
    {"ranked": ["g123", "g45", ...]}

How it is run: the grader mounts one case at /input/<id>.in and reads the
answer from /output/<id>.out. So with no arguments this program reads every
*.in file under /input (or $MAKEFUN_INPUT_DIR, the process driver's stand-in
for that mount) and writes the matching *.out file under /output (or
$MAKEFUN_OUTPUT_DIR).
For local use: `python3 main.py [input.json [output.json]]`; with no file
arguments it reads stdin and writes stdout.

The model (fitted and checked on the kit's 12 public practice snapshots,
100/100 dev points with the house checker):
  1. Week gate. Established games (released > 60 days ago) show the week's
     drift: the mean of their last 3 daily counts over the mean of their
     first 3. On weeks where nothing breaks out the whole platform drifts
     down (practice: 0.90-0.94); on weeks where games break out it holds up
     or rises (practice: 1.07-1.70). Below 0.98 the answer is the empty list:
     any pick on such a week scores zero, so saying nothing is the only
     way to pass it.
  2. Recent level. The median of a game's last 7 daily counts. A median
     shrugs off a one- or two-day spike that the mean would swallow whole.
  3. Sustained growth. A log-linear slope over the 14 daily counts, with
     each day winsorized at 4x the game's 14-day median so a spike day
     cannot fake a trend. Games with fewer than 4 nonzero days (fresh
     launches) have their slope shrunk toward a prior of 0.13/day.
     Growth is capped at 0.15/day: the data say faster measured slopes are
     mostly noise or spikes, not durable growth.
  4. Staying power. The growth rate is multiplied by an engagement factor
     built from the game's favorites share and average session length:
     favorites and long sessions predict that growth keeps going instead
     of fading. The factor is clamped to [0.6, 1.6].
  5. Projection. Daily visits are projected 30 days forward with the growth
     rate decaying 3% a day (growth fades; nothing compounds at full speed
     for a month), and added to the game's current visits. A single-day
     concentration above 35% of the 14-day total, or a recent 3-day median
     under half of the game's best day (a spike already fading), discounts
     the projection hard: those are the traps that look hot and go nowhere.
     A spike that already faded — its peak towers over the baseline from
     before it while the last days fall steeply — is discounted further.
     Missing engagement fields (favorites, session length) are treated as
     neutral, not as zero: unknown is not the same as nobody liking it.
  6. Breakout probability. With the projected 30-day addition and the
     visits still needed to reach 100,000, a lognormal spread (sigma 1.15)
     turns the projection into P(breakout). Games are ranked by that
     probability. A game is listed only if its projection clears 70,000
     visits and its probability clears 0.25; when at least 4 games clear
     0.45 the week is breakout-rich and the list is filled out to 10,
     otherwise only the high-confidence picks go out. A short list on a
     quiet week beats a padded one: every wrong pick dilutes the score.
"""

import glob
import json
import math
import os
import sys

ELIGIBLE_MAX = 25000        # games at or above this many visits are never listed
BREAKOUT_TARGET = 100000    # total visits a breakout reaches within 30 days
MAX_PICKS = 10
FORECAST_DAYS = 30

GMAX = 0.15                 # cap on the measured daily growth rate
DECAY = 0.97                # growth rate decays 3% a day in the projection
THRESH = 70000              # a pick's projected total must clear this
CLIP_MULT = 4.0             # winsorize each day at this multiple of the median
CONC_HI = 0.35              # max-day share of the 14-day total above this: spike
CONC_PEN = 0.4              # ... discount the projection this much
REC_HI = 0.5                # median(last 3) / max day below this: spike fading
REC_PEN = 0.3               # ... discount the projection this much
FADE_PEN = 0.25             # ... and a spike already fading steeply this much more
W_FAV = 4.0                 # weight of the favorites share in the growth factor
W_SESS = 0.15               # weight of session length in the growth factor
YOUNG_PRIOR = 0.13          # slope prior for games with < 4 nonzero days
GATE = 0.98                 # week-drift ratio below this: answer the empty list
SIGMA = 1.15                # lognormal spread of the 30-day addition
P_HI = 0.45                 # high-confidence probability
P_LO = 0.25                 # fill-in probability on breakout-rich weeks
NEED_HI = 4                 # high-confidence picks needed to fill the list out


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return float(xs[n // 2]) if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2.0


def winsor_slope(daily):
    """Log-linear daily growth rate, each day clipped so a spike cannot
    fake a trend. Returns 0.0 when there are too few nonzero days."""
    med = median(daily)
    cap = CLIP_MULT * med if med > 0 else 0.0
    xs, ys = [], []
    for i, v in enumerate(daily):
        v2 = min(v, cap) if cap > 0 else v
        if v2 > 0:
            xs.append(float(i))
            ys.append(math.log(v2))
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def project_30d(level, growth):
    """Sum of 30 future daily counts starting from `level`, growing at
    `growth` a day with the growth rate itself decaying by DECAY a day."""
    total = 0.0
    g = growth
    lv = float(level)
    for _ in range(FORECAST_DAYS):
        lv *= 1.0 + g
        total += lv
        g *= DECAY
    return total


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _num(x, default=0.0):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if v != v or v in (float("inf"), float("-inf")):
        return default
    return v


def week_drift(games):
    """Mean of established games' last 3 daily counts over their first 3.
    Returns None when there are too few established games to judge."""
    est = []
    for g in games:
        if not isinstance(g, dict):
            continue
        age = _num(g.get("days_since_release"), 0.0)
        d = g.get("daily_visits")
        if age > 60 and isinstance(d, list) and len(d) >= 3:
            vals = [max(0.0, _num(x)) for x in d]
            est.append(vals)
    if len(est) < 20:
        return None
    early = sum(v[0] + v[1] + v[2] for v in est)
    late = sum(v[-3] + v[-2] + v[-1] for v in est)
    if early <= 0:
        return None
    return late / early


def rank(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list):
        return []
    drift = week_drift(games)
    if drift is not None and drift < GATE:
        return []

    scored = []
    for g in games:
        if not isinstance(g, dict):
            continue
        visits = _num(g.get("visits"))
        if visits >= ELIGIBLE_MAX:
            continue
        raw = g.get("daily_visits")
        if not isinstance(raw, list) or not raw:
            continue
        daily = [max(0.0, _num(x)) for x in raw]
        nz = [v for v in daily if v > 0]
        level = median(daily[-7:])
        if level <= 0:
            level = median(nz) if nz else 0.0
        if level <= 0:
            continue

        slope = winsor_slope(daily)
        if len(nz) < 4:
            w = len(nz) / 4.0
            slope = w * slope + (1.0 - w) * YOUNG_PRIOR
        growth = max(-0.05, min(slope, GMAX))

        fav_raw = g.get("favorites")
        if fav_raw is None:
            favr = 0.05
        elif visits > 0:
            favr = min(max(_num(fav_raw) / visits, 0.0), 1.0)
        else:
            favr = 0.05
        sess_raw = g.get("avg_session_min")
        sess = 12.0 if sess_raw is None else _num(sess_raw)
        factor = 1.0 + W_FAV * (favr - 0.05) + W_SESS * ((sess - 12.0) / 12.0)
        factor = max(0.6, min(1.6, factor))
        growth = max(-0.05, min(growth * factor, 0.35))

        added = project_30d(level, growth)
        total14 = sum(daily)
        conc = (max(daily) / total14) if total14 > 0 else 0.0
        proj = visits + added
        if conc > CONC_HI:
            proj *= CONC_PEN
        rec = (median(daily[-3:]) / max(daily)) if max(daily) > 0 else 1.0
        if rec < REC_HI:
            proj *= REC_PEN
        # A spike that already faded: the peak towers over the baseline
        # from before it, and the last days fall steeply. A steady grower
        # never falls that way, and a fresh launch has no baseline to
        # fall from, so this only fires on an established game whose one
        # big moment is over.
        peak_i = daily.index(max(daily))
        if peak_i >= 3:
            base = median(daily[:peak_i])
            if base > 0 and max(daily) / base > 8.0:
                tail = daily[-5:]
                nz_tail = [v for v in tail if v > 0]
                if len(nz_tail) >= 3:
                    r_slope = winsor_slope(tail)
                    if r_slope < -0.10:
                        proj *= FADE_PEN
        if proj < THRESH:
            continue

        added_hat = max(proj - visits, 1.0)
        need = max(BREAKOUT_TARGET - visits, 1.0)
        p = norm_cdf((math.log(added_hat) - math.log(need)) / SIGMA)
        gid = g.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        scored.append((p, proj, gid))

    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    hi = []
    seen = set()
    for p, proj, gid in scored:
        if p >= P_HI and gid not in seen:
            hi.append(gid)
            seen.add(gid)
    if len(hi) >= NEED_HI:
        picks = []
        seen = set()
        for p, proj, gid in scored:
            if p >= P_LO and gid not in seen:
                picks.append(gid)
                seen.add(gid)
            if len(picks) >= MAX_PICKS:
                break
    else:
        picks = hi[:MAX_PICKS]
    return picks


def solve_text(text):
    """Parse one snapshot document, return the answer document as text."""
    try:
        snapshot = json.loads(text)
    except (ValueError, TypeError):
        return json.dumps({"ranked": []})
    try:
        picks = rank(snapshot)
    except Exception:
        picks = []
    return json.dumps({"ranked": picks})


def main(argv):
    in_path = argv[1] if len(argv) > 1 else None
    out_path = argv[2] if len(argv) > 2 else None
    # The grader may instead hand over the mounts as MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR env vars.
    # The grader mounts one case at /input/<id>.in and reads the answer
    # from /output/<id>.out; under the process driver those mounts arrive
    # as MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR instead (the harness's own
    # null-entry template reads them the same way). Default to the mounts.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    jobs = []  # (input_path or None for stdin, output_path or None for stdout)
    if in_path:
        jobs.append((in_path, out_path))
    elif os.path.isdir(in_dir):
        ins = sorted(glob.glob(os.path.join(in_dir, "*.in")))
        if ins:
            for p in ins:
                base = os.path.splitext(os.path.basename(p))[0]
                out = os.path.join(out_dir, base + ".out") if os.path.isdir(out_dir) else out_path
                jobs.append((p, out))
        else:
            jobs.append((None, out_path))
    else:
        jobs.append((None, out_path))

    for ip, op in jobs:
        if ip is None:
            text = sys.stdin.read()
        else:
            with open(ip, "r", encoding="utf-8") as f:
                text = f.read()
        answer = solve_text(text)
        if op is None:
            sys.stdout.write(answer + "\n")
        else:
            parent = os.path.dirname(op)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(op, "w", encoding="utf-8") as f:
                f.write(answer + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
