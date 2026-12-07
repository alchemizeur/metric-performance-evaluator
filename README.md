# Metric Performance Evaluator

*A video walkthrough is coming soon.*

It would be nice if every KPI traced back to a single, direct metric. But most businesses (assuming you're not running a lemonade stand) run on a web of interconnected metrics. There are several names for this: KPI trees, metric trees, driver trees. Data professionals can get caught spiraling through investigation after investigation of a single metric, while the strategic question goes unanswered: "How is the business doing?"

The Metric Performance Evaluator answers it at a glance: daily, weekly and monthly performance for every metric, each scored against its own history.

- Every summary is backed by a deterministic ranking of what to investigate: it walks down the metric tree to the lowest metric that moved, and the same data always gives the same answer.
- Slow drifts get caught too: a trend check flags metrics moving steadily the wrong way, compared with the same time last year so a normal season doesn't count.
- An optional "Ask the data" panel answers questions from fixed rules, or from an LLM interpreter / assistant you attach.
- The Metric Performance Evaluator checks both performance and data quality metrics, so a broken tracking tag shows up before anyone chases a drop that isn't real.

The backend data is two simulated businesses, each with planted changes as an answer key, and the Dataset dropdown switches between them:

- **Store:** a home goods retailer with 400 products and 4,000 to 6,000 visitors a day, three years of traffic, orders and refunds, growing about 1.5% a month, with weekly and seasonal rhythms, sales, Black Friday and Christmas, plus twelve kinds of planted changes.
- **Subscription app:** about 3,000 site visitors a day, a 14-day free trial, then a monthly or annual plan. It has its own metric tree, groups, splits and funnel, and seven planted changes.

On five held-out seeds, every dataset kept quiet periods under 1% beyond ±3 SD in every view:

| dataset | daily | weekly | monthly | meets the bar |
|---|---|---|---|---|
| Store | 0.49% · SD 1.03 | 0.80% · SD 1.07 | 0.11% · SD 0.92 | yes |
| Subscription app | 0.41% · SD 1.00 | 0.55% · SD 1.05 | 0.52% · SD 1.08 | yes |

> Results on five seeds that no decision was made on (101 to 105), last 18 months. The bar: under 1% of quiet cards outside ±3 SD, and a quiet-score SD between 0.9 and 1.1.


The result, therefore, is a _scorecard of scorecards_: an assessment of the holistic health of a business, at a glance.

`scorecard.py --dataset <name>` reproduces these and writes the full tables for every version of the model.

![The scorecard](docs/scorecard.png)

## Assumptions

- **You have a semantic layer.** Every metric is already defined in one place: its name, description, calculation, direction and how it combines with other metrics. Here that is `metrics.yml`.
  If you don't know what a semantic layer is, I suggest you read: [The missing piece of the modern data stack](https://benn.substack.com/p/metrics-layer) by Benn Stancil. I'll be doing a write-up of my own soon and will link it here.
- **Enough history, and enough volume.** A metric isn't scored until it has 8 periods behind it (8 same weekdays for the daily view, 8 weeks, or 8 months). Full baselines use six months of history, or up to twelve for the monthly view. It also helps to have enough activity each period for everyday noise to stay smaller than the changes worth catching. A metric that's usually 0, or the same small number, has nothing to score against, so it simply reads Steady (more in [Relevance](#closing-remarks)).
- **The recent past is a fair measure.** "Normal" means the metric's own recent history, not a target or a goal. There were no recent data restructures left unreconciled, like a tracking change or a redefined metric that wasn't backfilled. Planned unusual days, like sales and holidays, go in `known_events.yml`, a small table with each event's name, kind, start date and end date, so they stay out of the baseline and don't skew the days after.
- **The metrics form a tree whose math adds up.** Children multiply, subtract or sum into their parent. That's what lets the investigate ranking point at the metric doing the driving.
- **Continuous data monitoring.** Data arrives every period. A small gap is filled rather than thrown away: a week missing up to 1 day, or a month missing up to 3, has its totals scaled up in proportion to the days present and is labeled "estimated" on the page, while rates and averages use only the days present. A missing day in the daily view, or a gap past those limits, shows as "No data" rather than a false drop. The limits are `fill_missing_days` in `settings.yml`.
- **Patterns are regular:** a weekly rhythm, a steady trend, and day-to-day noise that's mostly independent. Real data with streaky noise can drift from this. There is a solution to this! See the calibration step in [Metric Scoring Methodology](#metric-scoring-methodology).

## Walkthrough

1. **Pick a Date.** A business changes over time, so the simulated store does too: it grows, has its seasons, runs sales and hits a few bumps across three years. That means you can time travel. The bar under the header sets the "as of" date, and every card is scored with only what was known on that day. Drag the slider or use the arrows to step back in time. Lilac marks on the track are known events like sales, red marks are planted changes, and the "Go to" list jumps straight to one.

   ![Scrubbing the time bar back and forth: the date, states and percentages change with it](docs/pick-a-date.gif)

2. **Read the Summary.** Three primary cards show the state of the chosen date in each grain: daily, weekly and monthly. The large card leads with the detail: the overall state, the share of metrics on track or better, and up to three things to investigate first. "View Daily", "View Weekly" and "View Monthly" cycle which one leads.

   ![The summary cycling between daily, weekly and monthly in the lead](docs/read-the-summary.gif)

   > **Why can 94% be Exceeding while 100% is only Healthy?** The percentage counts metrics on track or better. The state asks whether more metrics landed on one side than chance would explain, which is about 3 per side. On Jun 21, 2026, six daily metrics were above expected, so the day reads Exceeding even though three weren't on track. In May, every metric was on track, so there was no cluster on either side and it reads Healthy.

3. **Scan the Metric Cards.** Below the primary cards are all of the dependency metrics, one card each. On a card you can see its status and type icons, its score in SD, its latest value, how far that is from expected, how many periods in a row it has been on that side, a drift note when its trend is moving the wrong way, and a sparkline of its recent history drawn against its normal range, so a tiny wiggle stays small. Hover a card to see what the metric means and how it's calculated, both read straight from the [semantic layer](#the-semantic-layer).

   Each card is tinted by its status, so a glance shows where things stand. A status is where the metric's score lands against its own expected range, read in the direction that's better for the business.

   <details>
   <summary>The Default Statuses</summary>

   | status | when |
   |---|---|
   | Exceeding | beyond 3 SD on the better side |
   | Approaching optimal | 2 to 3 SD on the better side |
   | On track | within ±2 SD |
   | Approaching suboptimal | 2 to 3 SD on the worse side |
   | Needs attention | beyond 3 SD on the worse side |
   | High, Unusually high, Low, Unusually low | the same bands, for metrics with no better direction |
   | Steady | the history never varies and today matches it |
   | Changed | the history never varies and today doesn't match it |
   | Not enough history | fewer than 8 periods to compare against |
   | No data | the period is missing, not complete yet, or has a gap past the fill limit |

   </details>

   The cards are also grouped by type: the store's are Revenue drivers, Engagement and Data quality, and the app's are Subscriptions, Growth, Engagement and Data quality. These are only these datasets' groupings. Replace them with whatever components you find yourself thinking about metrics in, like revenue metrics, engagement metrics or subsets of users. Each metric's group is its `tree` in the semantic layer, and each group's name, icon and colors are set in the dataset's `groups.yml`.

   ![Metric cards, one showing its definition](docs/metric-cards.png)

4. **Investigate a Metric (Optional).** Click a card to investigate it yourself, or press **Assign an agent to investigate** to hand it to an agent (see [Attaching an Interpreter / Assistant](#attaching-an-interpreter--assistant)). This is an agentic-first interpretation: the metric's page opens with a summary written by fixed rules from the same numbers an attached agent receives, so a person and an agent start from the same facts. Below it: where today sits on the −3 to +3 SD scale, its history against the expected range, its definition, its components, and its splits.

   ![Clicking the Shipping rate card opens its own page](docs/open-a-metric.png)

5. **Follow the Funnel.** For funnel metrics, the conversion funnel lays out each step from visitors to purchase: this period's count as a thick bar over the expected count as a thin one, the status of the rate that feeds each step, its share of the step before, and how many were lost there. It shows where along the path a drop-off changed.

   ![The conversion funnel](docs/funnel.png)

6. **Ask the Data.** The "Ask the data" button opens a panel that answers from fixed rules, or from an interpreter / assistant you attach (see [Attaching an Interpreter / Assistant](#attaching-an-interpreter--assistant)).

   ![The Ask the data panel answering "How is the business doing?"](docs/ask-the-data.png)

## The Semantic Layer

If you don't know what a semantic layer is, I highly recommend [The missing piece of the modern data stack](https://benn.substack.com/p/metrics-layer) by Benn Stancil, a short, vendor-neutral essay on why each metric should be defined once, in one place, and reused everywhere it's reported. For a longer watch, InterWorks' [Data 101: The Preeminence of the Semantic Layer](https://interworks.com/videos/data-101-the-preeminence-of-the-semantic-layer/) walks through its history and why AI needs it. I'll be writing up my own interpretation in the future.

Without one, every dashboard, notebook and analyst ends up with their own version of "conversion rate," and the numbers quietly drift apart. A scorecard built on top of that would be scoring the disagreements. With one, each metric is defined once, so the card, the hover definition, the metric page, the tree math and any attached agent all read the same definition. Change it in one place, and everything follows.

In this project, each dataset has that one place: the store's is `datasets/store/metrics.yml`. Here is one entry:

```yaml
- id: shipping_rate
  label: "Shipping rate"
  description: "Share of visitors who started checkout and entered shipping details."
  unit: rate
  ideal_direction: up
  tree: revenue
  parent: checkout_completion_rate
  num: shippers
  den: checkouts
```

| field | what it means | what uses it |
|---|---|---|
| `id`, `label` | The metric's key and display name. | Everything. |
| `description` | One plain sentence. | The hover definition and the metric page. |
| `num`, `den` | The counts it is calculated from: `num ÷ den`, or just `num` for a count. `median` instead names a list whose middle value is taken. | The metric tables. |
| `unit` | money, count, rate, ratio, seconds, or net (a count that can go negative). | Number formatting; money and counts are scored on a log scale, rates on log-odds. |
| `ideal_direction` | Which direction is better for the business: up, down or none. | Whether a move counts as optimal or suboptimal. |
| `tree` | The group it belongs to, from `groups.yml`. | The type filters and card icons. |
| `parent`, `children`, `op` | Where it sits in the tree, and how its children rebuild it (`*` multiply, `-` subtract). | The breadcrumb, related metrics, the investigate rule, and a test that every tree adds up exactly. |
| `sum_of` | A dimension whose segments add up to it. | The same test. |
| `beside` | Sits under its parent without being one of the children that rebuild it. | The definition panel. |
| `kind: stock` | A running total, like active subscribers or MRR: today's value is yesterday's plus what changed. | Scoring: it's scored on its change from the previous period, not its level. |
| `segments: false` | Not split by the dataset's dimensions (for the store: channel, device, new or returning). | The metric tables and the definition panel. |

## Metric Scoring Methodology

Each metric's latest complete period is compared with its own recent history: six months for the daily and weekly views, and up to twelve months for the monthly view.

- **Expected value and spread** come from that history. The default is median and MAD (median absolute deviation: the typical distance from the median, which one extreme day can't drag around), with the trend removed, and for the daily view only the same weekday is compared.
- **The score** is the distance from expected in standard deviations. Inside ±2 is on track. Between 2 and 3 is approaching optimal or suboptimal. Beyond 3 is exceeding or needs attention. For a metric where lower is better, the sides swap.
- **One-off spikes** are scored and then left out of later baselines. A move that lasts becomes the new level.
- **Rates** are scored on log-odds, so their expected values and bands always stay between 0% and 100%. A rate of exactly 0% or 100% on a small day is nudged with the usual small-sample adjustment, (successes + ½) ÷ (tries + 1).
- **Known events** such as sales are scored but kept out of baselines.
- **Running totals** (`kind: stock`) are scored on their change from the previous period. A lasting change in growth gets flagged when it happens and then becomes the new normal, instead of flagging for months because the total never returns to the old trend.

Each dataset's `settings.yml` chooses the version of the model its cards use.

**Drift.** A single unusual period is one question; a slow slide is another, and the SD score misses most slow slides because removing the trend treats a steady slide as the expected path. So every metric also gets a drift check: over the last 91 days, 13 weeks or 6 months, a Mann–Kendall trend test and Sen's slope ask whether it is moving steadily one way and by how much. A metric is marked as drifting when the trend is clear (p < 0.01), points the wrong way for its `ideal_direction`, and adds up to at least a 1% change. The check runs on each value compared with the same time last year, so a normal season or steady growth doesn't count. Drifting metrics appear on their cards, in their summaries, and in "Investigate first," lowest in the tree first. The settings are under `drift` in `settings.yml`.

Comparing with last year has one trap: a lasting change a year ago, like a price increase, makes this year look like it's slipping once the change turns a year old. So every drift is also investigated deterministically. The build checks the metric's own trend without the comparison: if this year's own numbers are sliding too, it's a real slide. If they're flat, the drift is against last year only, and the page looks for a sudden jump in last year's stretch and names it ("mostly echoes a +4.8% jump around Sep 10, 2025, now a year old"). A person or an attached agent gets the same facts.

On the held-out seeds, the drift check caught the planted slow slide on 5 of 5 in the daily view for both the store and the app (the SD score alone caught 1 of 5), after a typical 11 days in the store and 27 in the app. Quiet metrics were marked as drifting on 1.4% of days in the store and under 0.1% in the app.

The bands also allow for the fact that the center and spread are estimated from a limited history. Three numbers in `settings.yml` set that allowance (`robust_dof`, `widen_flat`, `widen_trend`), and the defaults make quiet periods score with an SD of about 1 on simulated data. Expect some minor calibration on real data: list your known incidents in `known_events.yml` so they don't count as quiet, run `scorecard.py` on your own history, and check that quiet periods land near SD 1, with under 1% beyond ±3.

## Limitations

- The page is built for desktop. It works on a phone but isn't optimized for one.
- A status means "unusual for this metric", not "bad for the business".
- Which side counts as better comes from each metric's `ideal_direction` field in the semantic layer: up, down or none. Set it wrong and the metric's statuses flip. A bounce rate marked `ideal_direction: up` would read as Exceeding while it climbs.
- One low day can be an ordinary low day or the start of a problem. Only the following periods tell which, so each card shows its streak, and the weekly and monthly views show whether a move persists.
- The SD score alone recognizes slow declines late or not at all; the drift check is what catches them, and it needs a year of history before it can compare with last year.
- Comparing with last year means last year's unusual periods echo: a change or spike last year can make this year look like it's drifting. The investigation names the echo when it can, but the metric is still marked as drifting, which is the likeliest source of the store's 1.4% of quiet days marked as drifting, since the store plants more changes than the app.
- Scoring rates on log-odds judges them by relative moves, so a small rate rising a couple of points reads as a smaller event than it would on a straight scale. On the held-out seeds, a refund-rate spike was caught on 2 of 5 instead of 5 of 5.
- Filling a gap in proportion slightly overstates distinct counts like visitors, because some visitors come back across days. At a 1-day or 3-day limit the effect is small, and the period is labeled as estimated.

## Initiate and Build

There's no data in the repo. `build.py` generates both simulated datasets and scores them. The simulation runs from a fixed seed, so every build produces the same data and the same numbers. Tested on Python 3.11.

```
git clone https://github.com/alchemizeur/metric-performance-evaluator.git
cd metric-performance-evaluator
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python build.py
python3 -m http.server 8769
```

The build takes about a minute and writes everything to `out/`, which stays out of git. Then open `http://127.0.0.1:8769/page/`.

To run the tests, and to reproduce the store's results at the top (add `--dataset app` for the app):

```
.venv/bin/python -m pytest
.venv/bin/python scorecard.py --seeds 101 102 103 104 105 --label held-out
```

## File Breakdown

| path | what's in it |
|---|---|
| `page/index.html` | The page. Reads `out/<dataset>/results.json`. |
| `evaluator/score.py` | The scoring model: baseline, center and spread, trend, spike rule, statuses, streaks. |
| `evaluator/overview.py` | The overall state for each view. |
| `evaluator/drift.py` | The drift check: the trend test against last year. |
| `evaluator/metrics.py` | Turns a dataset's counts into metric tables and checks every tree identity. |
| `evaluator/scorecard.py` | The backtest against the answer key. |
| `evaluator/results.py` | Packs the scores into the files the page reads. |
| `datasets/store/` | One dataset: a simulated online store. |
| `datasets/store/metrics.yml` | The semantic layer: each metric's description, calculation, direction and place in the tree. |
| `datasets/store/settings.yml` | Which version of the model its cards use, and its calibration. |
| `datasets/store/groups.yml` | The groups metrics are sorted into: name, icon and colors. |
| `datasets/store/known_events.yml` | A table of dates expected to be unusual: each event's name, kind, start and end. |
| `datasets/store/generate.py` | The seeded simulation and the planted changes. |
| `datasets/store/facts.py`, `events.py` | Counts per period and segment; the clickstream export. |
| `datasets/app/` | A subscription app: its own simulator, semantic layer, groups and settings. |
| `build.py`, `scorecard.py` | The two commands. `build.py` builds every dataset; `--dataset <name>` builds one. |
| `preview/` | A plain chart page of a dataset's raw numbers. |
| `tests/` | The data, the model, the overall state, and checks every dataset must pass. |
| `out/` | Everything generated, including `datasets.json`, the list the Dataset dropdown reads. Not in git. |

## Adding a Dataset

Make `datasets/<name>/` with an `__init__.py` whose `load(seed=None)` returns the same keys as the store's, plus its own `metrics.yml`, `groups.yml` and `settings.yml` (`settings.yml` also names the funnel steps and the dimensions the metric pages split by). There are two examples to copy: `store` and `app`, each with its own simulator. Then run `build.py --dataset <name>`. `tests/test_datasets.py` checks every dataset: its tree adds up, its groups, funnel and dimensions point at real metrics, and its answer key names real metrics. The build adds it to `out/datasets.json`, and it appears in the page's Dataset dropdown. A link can open one directly with `?dataset=<name>`.

## Attaching an Interpreter / Assistant

With nothing attached, the "Ask the data" panel answers from fixed rules. To attach an interpreter / assistant, give the page one function:

```js
scorecard.connect(async (question, context) => "answer text");
```

`context` is the current view: dataset, as-of date, grain, period, overall state, and every metric's description, value, expected value, score, status and streak. `scorecard.context()` returns the same object.

Every metric page also has an **Assign an agent to investigate** button. It sends the attached agent the question plus that metric's full file: everything in `context`, and the metric's definition, its summary, its history with the ±2 and ±3 SD bands, its parent and components, and every split by the dataset's dimensions. `scorecard.metric(id)` returns the same file, and `scorecard.investigate(id)` presses the button.

With no agent attached, the button falls back to a rule-based investigation: the summary, which segments and components are outside ±2 SD, and how many recent periods were too.

## Data

All data is simulated from a fixed seed. Event names follow the public GA4 names. No real customer or company data is used.

## Closing Remarks

**Relevance.** William Kent's *Data and Reality* makes the case that data is a model of the world, shaped by choices about what to count and how, and never the world itself. This scorecard is one of those models. Its unit of measurement, how far a metric sits from its own normal in standard deviations, is built for ongoing business data rather than controlled tests: it shows where something unusual happened, and an A/B test is still the tool for proving why. It works best on dense metrics, with enough volume each period that everyday noise is smaller than the changes worth catching. In practice, that means mid-sized to large companies tracking many connected metrics. I also ran the store's simulator at a tiny scale, about 100 visitors and 3 orders a day. The scores stayed calibrated, but many cards simply read Steady, because a metric that's 0 most days has no spread to score against, so the weekly and monthly views carried more of the story.

This first version runs on simulated data on purpose: with planted changes, every status can be checked against an answer key. The next proof is real data. Google's GA4 sample of the Google Merchandise Store is free in BigQuery, though at about three months it suits the daily view more than six-month baselines.

The design is meant to travel. `metrics.yml` holds the same kind of definitions as [dbt](https://www.getdbt.com)'s semantic layer ([MetricFlow](https://docs.getdbt.com/docs/build/about-metricflow)) or [Cube](https://cube.dev), so a team could point this at the layer they already have, and dbt runs fully locally with [DuckDB](https://duckdb.org). From there, I'd like to add more example businesses to the Dataset dropdown, leave last year's unusual periods out of the drift comparison, and a daily digest that sends the summary and "investigate first" picks to email or Slack each morning.

Optionally, rates could get bands that account for each period's sample size, so small segments flag less often. Like the calibration in [Metric Scoring Methodology](#metric-scoring-methodology), that matters more on real data than on the simulation.

I hope you enjoy!

© 2026 alchemizeur. All rights reserved.
