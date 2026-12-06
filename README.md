# Metric anomaly explainer (working name)

A performance scorecard for a tree of business metrics. Each card scores a metric's latest day, week or month
against its own last six months and says how unusual it is. It is not an alarm: one odd day can be a blip, so
each card also shows how many periods in a row it has been above or below usual.

The page is built for desktop. It works on a phone but isn't optimized for one.

## Run it

```
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python build.py                 # build the data, score it, write out/store/
python3 -m http.server 8769               # then open http://127.0.0.1:8769/page/
.venv/bin/python -m pytest                # tests
.venv/bin/python scorecard.py             # backtest every model version against the answer key
```

## Where things are

| path | what's in it |
|---|---|
| `page/index.html` | The page: metric trees, funnel, click-through chart, time slider. Reads `out/<dataset>/results.json`. |
| `explainer/score.py` | The scoring model: baseline, center and spread, trend, spike rule, statuses, streaks. |
| `explainer/metrics.py` | Turns a dataset's counts into metric tables and checks every tree identity. |
| `explainer/scorecard.py` | The backtest: how honest the statuses are on quiet periods, and how soon planted changes are recognized. |
| `explainer/results.py` | Packs the scores into the files the page reads. |
| `datasets/store/` | One dataset: a made-up online store. |
| `datasets/store/metrics.yml` | Its metrics and how they combine into trees. |
| `datasets/store/settings.yml` | Which version of the model its cards use. |
| `datasets/store/known_events.yml` | Dates expected to be unusual (sales, holidays). |
| `datasets/store/generate.py` | The seeded simulation and the planted anomalies (the answer key). |
| `datasets/store/facts.py`, `events.py` | Counts per period and segment; the clickstream export. |
| `build.py`, `scorecard.py` | The two commands. |
| `preview/` | A plain chart page of a dataset's raw numbers: `.venv/bin/python preview/build.py`. |
| `tests/` | `test_store.py` (the data) and `test_score.py` (the model). |
| `out/` | Everything generated. Not in git; `build.py` recreates it. |

## Adding a dataset

Make `datasets/<name>/` with an `__init__.py` whose `load(seed=None)` returns the same keys as the store's, plus
its own `metrics.yml`, `settings.yml` and `known_events.yml`. Then `build.py --dataset <name>`.

## Attaching a chat assistant

The page has an "Ask the data" panel. With nothing attached it answers from fixed rules. To attach an assistant, give the page one function:

```js
scorecard.connect(async (question, context) => "answer text");
```

`context` is the current view: dataset, as-of date, grain, period, overall state, and every metric's description, value, expected value, score, status and streak. `scorecard.context()` returns the same object.
