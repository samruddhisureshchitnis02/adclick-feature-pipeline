# Predicting ad clicks in real time

**Will this person click this ad?** I built a system that answers that question while events are still streaming in, and I measured every part of it.

![Headline results](results/charts/banner.png)

![Animation: an ad view travels through the system and becomes a click chance](results/charts/pipeline_flow.gif)

## What this project is

Every time you open a web page, companies decide in a split second which ad to show you. To choose well, they need to guess how likely you are to click.

That guess depends on fresh facts. Did you click something a minute ago? Is this ad doing well today? In this field such facts are called **features**.

I built the full path on one laptop: making the events, turning them into features, training a model, and answering live requests. The people and ads are simulated. The system and all its measurements are real.

**Tools:** Python, Kafka, Spark, Redis, PyTorch, FastAPI, nginx, Docker, Kubernetes, GitHub Actions.

## The scores

| What I measured | Result |
|---|---|
| Live events handled | 1,478,439 in 12 minutes |
| Speed of the stream | 2,053 events per second (target 2,000) |
| Events lost on the way to Kafka | 0 |
| Age of a feature when ready | 4.0 s typical, 6.8 s at p95 |
| Model score on an unseen day (AUC) | 0.7729 |
| Model score on live traffic (AUC) | 0.7566 |
| Future data leaked into training | 0 of 12,400 values checked |
| Time for one prediction, one client | 2.9 ms typical, 8.1 ms p99 |
| Most predictions per second | 1,119 |
| Failed requests when a scorer crashed | 0 of 33,547 |

**How to read AUC:** it says how well the model ranks clicks above non-clicks. 0.5 is guessing and 1.0 is perfect.

## How I built it, step by step

### Step 1: Create a world of people and ads

Instead of real ad data, I used a simulator that I wrote. That way I know exactly which patterns the model should find. It has 80,000 people, 500 ads and 50 websites. It produced 2.7 million ad views over 6 days.

The clicks are not random. They follow patterns, as in real life. Each ad category has its own best hours:

![Heatmap: click rate by ad category and hour](results/charts/clicks_by_hour.png)

The strongest pattern is recent behaviour. People who clicked in the last minute click again 21.7% of the time. People with no click in 24 hours do so only 4.3% of the time.

![Bar charts: click rate by time since last click, and by device](results/charts/click_drivers.png)

### Step 2: Build training data without cheating

This is where many click models go wrong. If the training data contains anything from the future, the model looks brilliant in tests and fails in real life. So every feature may only use what had already happened at that moment.

![Animation: a moving line marks now, and only events before it are counted](results/charts/no_peeking.gif)

Spark built 2,239,304 training rows this way. Then I checked the result:

| Check | Result |
|---|---|
| Feature values recomputed from the raw events | 12,400 |
| Values that did not match | 0 |
| Leaks caught in a version that cheats on purpose | 100% of clicked rows |

### Step 3: Find out which features matter

I added one group of features at a time and scored the model on a day it had never seen. Each score is the average of 3 training runs.

![Bar chart: AUC after adding each feature group](results/charts/feature_impact.png)

| Features used | AUC | Gain | Log loss | Change | AUC, simple model |
|---|---|---|---|---|---|
| Base facts only (ad, publisher, device, place) | 0.6402 |  | 0.2603 |  | 0.6420 |
| + user history | 0.7561 | +0.1159 | 0.2364 | -0.0240 | 0.7562 |
| + ad and campaign click rates | 0.7721 | +0.0159 | 0.2317 | -0.0046 | 0.7713 |
| + time of day | 0.7730 | +0.0010 | 0.2315 | -0.0002 | 0.7714 |

Log loss punishes wrong probabilities, so lower is better. **What a person did recently matters far more than anything else.** Time of day added very little on its own.

### Step 4: Train the model

I trained a PyTorch neural network and compared it with a simple baseline, logistic regression. Because I made the world, I also know the best score anyone could get. Even that is not 1.0, because clicks are partly luck.

![Bar chart: both models and the best possible score](results/charts/model_comparison.png)

| Model | AUC | Log loss | Calibration error | Predicted / real clicks |
|---|---|---|---|---|
| Logistic regression (simple baseline) | 0.7714 | 0.2320 | 0.0021 | 0.972 |
| **PyTorch model (used live)** | 0.7729 | 0.2314 | 0.0014 | 1.009 |
| Best possible score | 0.8417 | 0.2057 | 0.0013 | 1.016 |

The neural network wins by only 0.0015 AUC. The features did most of the work, not the fancy model.

### Step 5: Go live

Next I sent live events through Kafka. Spark updated the features every 5 seconds and stored them in Redis, where the model can read them quickly.

![Animation: replay of events per second and feature age during the live run](results/charts/live_run.gif)

| How old is a feature when it is ready? | Seconds |
|---|---|
| Typical (p50) | 4.0 |
| p95 | 6.8 |
| p99 | 12.3 |

![Line chart: feature age during the live run](results/charts/freshness.png)

The one tall spike came at about the time the load test started. It stayed below my alert limit.

### Step 6: Check that the model still works on live traffic

The model scored live ad views as they happened. Then I waited to see who really clicked.

| Where | Ad views | AUC | Log loss | Predicted / real clicks |
|---|---|---|---|---|
| Test day (unseen) | 448,364 | 0.7729 | 0.2314 | 1.009 |
| Live stream | 20,380 | 0.7566 | 0.2227 | 0.972 |

The live score is close to the test score. The predicted chances are also honest: when the model says one in ten, about one in ten people click. In this chart, dots on the dashed line are perfect.

![Line chart: predicted click chance against real click rate](results/charts/calibration.png)

I also recomputed the live features in batch, to be sure both sides count the same way:

| Count | Exactly equal | Total error |
|---|---|---|
| Person, last 5 minutes | 97.6% | 1.21% |
| Person, last 24 hours | 97.6% | 0.34% |
| Ad, last 1 hour | 45.0% | 0.62% |
| Ad, last 24 hours | 45.0% | 0.18% |

Busy ads get new events all the time, so a small timing difference changes their count a little. The total error stays small.

### Step 7: Measure the speed

I sent real ad views to the model from several clients at once, while the live stream kept running on the same laptop.

| Clients at once | Predictions per second | Typical (p50) | p95 | p99 | Errors |
|---|---|---|---|---|---|
| 1 | 314 | 2.9 ms | 4.8 ms | 8.1 ms | 0 |
| 4 | 906 | 3.6 ms | 8.6 ms | 13.7 ms | 0 |
| 16 | 1,094 | 13.1 ms | 26.2 ms | 41.1 ms | 0 |
| 64 | 1,119 | 50.5 ms | 99.3 ms | 151.5 ms | 0 |

![Histograms: response time for each number of clients](results/charts/latency.png)

### Step 8: Find a bottleneck and fix it

The first version had two scorers, but the test showed that one could end up doing all the work. I added a load balancer (nginx) that shares out every request.

![Animation: before the fix one scorer sits idle, after it both share the work](results/charts/load_balancer.gif)

![Bar charts: speed and response time before and after the load balancer](results/charts/load_balancer.png)

| Clients at once | Work done by the busiest scorer, before | After | Predictions per second, before | After |
|---|---|---|---|---|
| 1 | 100% | 50% | 451 | 314 |
| 4 | 100% | 50% | 642 | 906 |
| 16 | 100% | 51% | 574 | 1,094 |
| 64 | 51% | 50% | 1,126 | 1,119 |

The fix is not free. A single client is now slower, because each request makes one extra stop. At the highest load nothing changed, because both scorers were already busy.

I then killed one scorer while requests kept coming. 33,547 requests succeeded and 0 failed.

### Step 9: Watch for trouble

A model goes stale when the world changes. So a monitor compares live data with the training data and raises an alert when they differ too much.

![Bar chart: drift score of each user feature](results/charts/drift.png)

| Alert | Count |
|---|---|
| Features too old | 0 |
| Too few events | 0 |
| Data has changed | 3 of 17 features |

These alerts are correct. My live stream is busier than my history, so people see more ads per hour.

### Step 10: Run it on Kubernetes

Last, I ran the scorers and the event generator on a small Kubernetes cluster.

| Check | Result |
|---|---|
| Scorers running | 2 |
| Test requests with a valid answer | 200 of 200 |
| Events that arrived in Kafka | 31,162 of 31,162 |

## What I learned

- **Fresh behaviour beats fixed facts.** Knowing what someone just did helped more than knowing the ad, the website or the city.
- **Good features beat a fancy model.** The simple model came very close to the neural network.
- **Measure who does the work.** Half of my scoring capacity sat idle, and I only saw it once I counted who answered.
- **Things break.** I wrote down what went wrong and how I fixed it in [LOG.md](LOG.md).


## Run it yourself

You need Docker and 16 GB of RAM. On Windows, use WSL2.

```bash
make all      # the full run: data, training, live stream, tests, charts, this README
make smoke    # a small, quick version
make test     # the unit tests
make verify   # check every number in this README against the results files
make k8s      # the Kubernetes test
make clean    # remove containers and data
```

One full run took 24 minutes, plus the first image build.

![Bar chart: minutes per stage](results/charts/stage_times.png)

The numbers above are filled in from [results/](results/), not typed by hand. To change the text, edit [docs/README.template.md](docs/README.template.md).
