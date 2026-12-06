# roblox-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/lufeng69/roblox-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/lufeng69/roblox-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

ROBLOX RADAR — an offline forecaster that reads one JSON snapshot of Roblox game records and ranks the new titles under 25,000 visits most likely to pass 100,000 visits within the following month. Python 3.13, standard library only, no network, fully deterministic.
It runs fully offline, Python standard library only — no network access and no third-party dependencies.

## The model

Built and checked on the kit's 12 public practice snapshots (100/100 dev points with the house checker). It scores only what the snapshot itself shows — never names, creators, ids or dates, which carry no signal:

```
week gate    = mean of established games' last 3 daily counts /
               mean of their first 3. Below 0.98 the answer is empty:
               on a week where nothing breaks out any pick scores zero.
recent level = median of the game's last 7 daily counts (a median
               shrugs off a one- or two-day spike).
growth       = log-linear slope of the 14 daily counts, each day
               winsorized at 4x the game's 14-day median, capped at
               0.15/day; games with < 4 nonzero days shrink toward a
               prior of 0.13/day. Multiplied by an engagement factor
               from favorites share and session length, clamped
               to [0.6, 1.6].
projection   = current visits + 30 days of daily visits growing at
               that rate, the rate itself decaying 3% a day.
               A max-day share over 35% of the 14-day total, or a
               recent 3-day median under half the best day (a spike
               already fading), discounts the projection hard.
probability  = lognormal P(projected addition >= visits still needed
               to reach 100,000), spread sigma 1.15. Ranked by this
               probability; listed only if the projection clears
               70,000 visits. When 4+ games clear 0.45 the list fills
               out to 10, otherwise only the high-confidence picks
               go out — a short list on a quiet week beats a padded
               one, because every wrong pick dilutes the score.
```

## Run it

The grader mounts one case at `/input/<id>.in` and reads `/output/<id>.out`:

```sh
python3 main.py
```

Locally, pass files or use stdin/stdout:

```sh
python3 main.py snapshot.json answer.json
cat snapshot.json | python3 main.py
```
