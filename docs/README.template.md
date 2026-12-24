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
| Live events handled | {{ generator.json : events_sent : ,d }} in {{ generator.json : seconds : min|.0f }} minutes |
| Speed of the stream | {{ generator.json : events_per_s : ,.0f }} events per second (target {{ config : live_events_per_second : ,.0f }}) |
| Events lost on the way to Kafka | {{ generator.json : delivery_failures : d }} |
| Age of a feature when ready | {{ monitoring.json : freshness_s.p50 : .1f }} s typical, {{ monitoring.json : freshness_s.p95 : .1f }} s at p95 |
| Model score on an unseen day (AUC) | {{ model_metrics.json : deep.auc : .4f }} |
| Model score on live traffic (AUC) | {{ live_evaluation.json : accuracy.auc : .4f }} |
| Future data leaked into training | {{ leakage_audit.json : values_mismatched : d }} of {{ leakage_audit.json : values_checked : ,d }} values checked |
| Time for one prediction, one client | {{ load_test.json : levels.0.latency_ms.p50 : .1f }} ms typical, {{ load_test.json : levels.0.latency_ms.p99 : .1f }} ms p99 |
| Most predictions per second | {{ load_test.json : levels.3.requests_per_s : ,.0f }} |
| Failed requests when a scorer crashed | {{ failover.json : requests_failed : d }} of {{ failover.json : requests_ok : ,d }} |

**How to read AUC:** it says how well the model ranks clicks above non-clicks. 0.5 is guessing and 1.0 is perfect.

## How I built it, step by step

### Step 1: Create a world of people and ads

Instead of real ad data, I used a simulator that I wrote. That way I know exactly which patterns the model should find. It has {{ config : n_users : ,d }} people, {{ config : n_ads : d }} ads and {{ config : n_publishers : d }} websites. It produced {{ history.json : rows.impressions : M|.1f }} million ad views over {{ history.json : days : d }} days.

The clicks are not random. They follow patterns, as in real life. Each ad category has its own best hours:

![Heatmap: click rate by ad category and hour](results/charts/clicks_by_hour.png)

The strongest pattern is recent behaviour. People who clicked in the last minute click again {{ data_summary.json : by_time_since_click.0.ctr : pct|.1f }}% of the time. People with no click in 24 hours do so only {{ data_summary.json : by_time_since_click.6.ctr : pct|.1f }}% of the time.

![Bar charts: click rate by time since last click, and by device](results/charts/click_drivers.png)

### Step 2: Build training data without cheating

This is where many click models go wrong. If the training data contains anything from the future, the model looks brilliant in tests and fails in real life. So every feature may only use what had already happened at that moment.

![Animation: a moving line marks now, and only events before it are counted](results/charts/no_peeking.gif)

Spark built {{ training_data.json : rows : ,d }} training rows this way. Then I checked the result:

| Check | Result |
|---|---|
| Feature values recomputed from the raw events | {{ leakage_audit.json : values_checked : ,d }} |
| Values that did not match | {{ leakage_audit.json : values_mismatched : d }} |
| Leaks caught in a version that cheats on purpose | {{ leakage_audit.json : control_detected_share : pct|.0f }}% of clicked rows |

### Step 3: Find out which features matter

I added one group of features at a time and scored the model on a day it had never seen. Each score is the average of {{ feature_impact.json : seeds : d }} training runs.

![Bar chart: AUC after adding each feature group](results/charts/feature_impact.png)

| Features used | AUC | Gain | Log loss | Change | AUC, simple model |
|---|---|---|---|---|---|
| Base facts only (ad, publisher, device, place) | {{ feature_impact.json : groups.0.auc : .4f }} |  | {{ feature_impact.json : groups.0.log_loss : .4f }} |  | {{ feature_impact.json : groups.0.logreg_auc : .4f }} |
| + user history | {{ feature_impact.json : groups.1.auc : .4f }} | {{ feature_impact.json : groups.1.auc_gain : +.4f }} | {{ feature_impact.json : groups.1.log_loss : .4f }} | {{ feature_impact.json : groups.1.log_loss_change : +.4f }} | {{ feature_impact.json : groups.1.logreg_auc : .4f }} |
| + ad and campaign click rates | {{ feature_impact.json : groups.2.auc : .4f }} | {{ feature_impact.json : groups.2.auc_gain : +.4f }} | {{ feature_impact.json : groups.2.log_loss : .4f }} | {{ feature_impact.json : groups.2.log_loss_change : +.4f }} | {{ feature_impact.json : groups.2.logreg_auc : .4f }} |
| + time of day | {{ feature_impact.json : groups.3.auc : .4f }} | {{ feature_impact.json : groups.3.auc_gain : +.4f }} | {{ feature_impact.json : groups.3.log_loss : .4f }} | {{ feature_impact.json : groups.3.log_loss_change : +.4f }} | {{ feature_impact.json : groups.3.logreg_auc : .4f }} |

Log loss punishes wrong probabilities, so lower is better. **What a person did recently matters far more than anything else.** Time of day added very little on its own.

### Step 4: Train the model

I trained a PyTorch neural network and compared it with a simple baseline, logistic regression. Because I made the world, I also know the best score anyone could get. Even that is not 1.0, because clicks are partly luck.

![Bar chart: both models and the best possible score](results/charts/model_comparison.png)

| Model | AUC | Log loss | Calibration error | Predicted / real clicks |
|---|---|---|---|---|
| Logistic regression (simple baseline) | {{ model_metrics.json : logistic_regression.auc : .4f }} | {{ model_metrics.json : logistic_regression.log_loss : .4f }} | {{ model_metrics.json : logistic_regression.expected_calibration_error : .4f }} | {{ model_metrics.json : logistic_regression.predicted_over_actual : .3f }} |
| **PyTorch model (used live)** | {{ model_metrics.json : deep.auc : .4f }} | {{ model_metrics.json : deep.log_loss : .4f }} | {{ model_metrics.json : deep.expected_calibration_error : .4f }} | {{ model_metrics.json : deep.predicted_over_actual : .3f }} |
| Best possible score | {{ model_metrics.json : oracle.auc : .4f }} | {{ model_metrics.json : oracle.log_loss : .4f }} | {{ model_metrics.json : oracle.expected_calibration_error : .4f }} | {{ model_metrics.json : oracle.predicted_over_actual : .3f }} |

The neural network wins by only {{ model_metrics.json : deep_minus_logreg_auc : .4f }} AUC. The features did most of the work, not the fancy model.

### Step 5: Go live

Next I sent live events through Kafka. Spark updated the features every {{ config : trigger_s : d }} seconds and stored them in Redis, where the model can read them quickly.

![Animation: replay of events per second and feature age during the live run](results/charts/live_run.gif)

| How old is a feature when it is ready? | Seconds |
|---|---|
| Typical (p50) | {{ monitoring.json : freshness_s.p50 : .1f }} |
| p95 | {{ monitoring.json : freshness_s.p95 : .1f }} |
| p99 | {{ monitoring.json : freshness_s.p99 : .1f }} |

![Line chart: feature age during the live run](results/charts/freshness.png)

The one tall spike came at about the time the load test started. It stayed below my alert limit.

### Step 6: Check that the model still works on live traffic

The model scored live ad views as they happened. Then I waited to see who really clicked.

| Where | Ad views | AUC | Log loss | Predicted / real clicks |
|---|---|---|---|---|
| Test day (unseen) | {{ model_metrics.json : rows.test : ,d }} | {{ model_metrics.json : deep.auc : .4f }} | {{ model_metrics.json : deep.log_loss : .4f }} | {{ model_metrics.json : deep.predicted_over_actual : .3f }} |
| Live stream | {{ live_evaluation.json : with_final_label : ,d }} | {{ live_evaluation.json : accuracy.auc : .4f }} | {{ live_evaluation.json : accuracy.log_loss : .4f }} | {{ live_evaluation.json : accuracy.predicted_over_actual : .3f }} |

The live score is close to the test score. The predicted chances are also honest: when the model says one in ten, about one in ten people click. In this chart, dots on the dashed line are perfect.

![Line chart: predicted click chance against real click rate](results/charts/calibration.png)

I also recomputed the live features in batch, to be sure both sides count the same way:

| Count | Exactly equal | Total error |
|---|---|---|
| Person, last 5 minutes | {{ live_evaluation.json : parity.user_5m.exact_share : pct|.1f }}% | {{ live_evaluation.json : parity.user_5m.total_abs_error_share : pct|.2f }}% |
| Person, last 24 hours | {{ live_evaluation.json : parity.user_24h.exact_share : pct|.1f }}% | {{ live_evaluation.json : parity.user_24h.total_abs_error_share : pct|.2f }}% |
| Ad, last 1 hour | {{ live_evaluation.json : parity.ad_1h.exact_share : pct|.1f }}% | {{ live_evaluation.json : parity.ad_1h.total_abs_error_share : pct|.2f }}% |
| Ad, last 24 hours | {{ live_evaluation.json : parity.ad_24h.exact_share : pct|.1f }}% | {{ live_evaluation.json : parity.ad_24h.total_abs_error_share : pct|.2f }}% |

Busy ads get new events all the time, so a small timing difference changes their count a little. The total error stays small.

### Step 7: Measure the speed

I sent real ad views to the model from several clients at once, while the live stream kept running on the same laptop.

| Clients at once | Predictions per second | Typical (p50) | p95 | p99 | Errors |
|---|---|---|---|---|---|
| {{ load_test.json : levels.0.clients : d }} | {{ load_test.json : levels.0.requests_per_s : ,.0f }} | {{ load_test.json : levels.0.latency_ms.p50 : .1f }} ms | {{ load_test.json : levels.0.latency_ms.p95 : .1f }} ms | {{ load_test.json : levels.0.latency_ms.p99 : .1f }} ms | {{ load_test.json : levels.0.errors : d }} |
| {{ load_test.json : levels.1.clients : d }} | {{ load_test.json : levels.1.requests_per_s : ,.0f }} | {{ load_test.json : levels.1.latency_ms.p50 : .1f }} ms | {{ load_test.json : levels.1.latency_ms.p95 : .1f }} ms | {{ load_test.json : levels.1.latency_ms.p99 : .1f }} ms | {{ load_test.json : levels.1.errors : d }} |
| {{ load_test.json : levels.2.clients : d }} | {{ load_test.json : levels.2.requests_per_s : ,.0f }} | {{ load_test.json : levels.2.latency_ms.p50 : .1f }} ms | {{ load_test.json : levels.2.latency_ms.p95 : .1f }} ms | {{ load_test.json : levels.2.latency_ms.p99 : .1f }} ms | {{ load_test.json : levels.2.errors : d }} |
| {{ load_test.json : levels.3.clients : d }} | {{ load_test.json : levels.3.requests_per_s : ,.0f }} | {{ load_test.json : levels.3.latency_ms.p50 : .1f }} ms | {{ load_test.json : levels.3.latency_ms.p95 : .1f }} ms | {{ load_test.json : levels.3.latency_ms.p99 : .1f }} ms | {{ load_test.json : levels.3.errors : d }} |

![Histograms: response time for each number of clients](results/charts/latency.png)

### Step 8: Find a bottleneck and fix it

The first version had two scorers, but the test showed that one could end up doing all the work. I added a load balancer (nginx) that shares out every request.

![Animation: before the fix one scorer sits idle, after it both share the work](results/charts/load_balancer.gif)

![Bar charts: speed and response time before and after the load balancer](results/charts/load_balancer.png)

| Clients at once | Work done by the busiest scorer, before | After | Predictions per second, before | After |
|---|---|---|---|---|
| {{ load_test.json : levels.0.clients : d }} | {{ load_test_before_gateway.json : levels.0.busiest_worker_share : pct|.0f }}% | {{ load_test.json : levels.0.busiest_worker_share : pct|.0f }}% | {{ load_test_before_gateway.json : levels.0.requests_per_s : ,.0f }} | {{ load_test.json : levels.0.requests_per_s : ,.0f }} |
| {{ load_test.json : levels.1.clients : d }} | {{ load_test_before_gateway.json : levels.1.busiest_worker_share : pct|.0f }}% | {{ load_test.json : levels.1.busiest_worker_share : pct|.0f }}% | {{ load_test_before_gateway.json : levels.1.requests_per_s : ,.0f }} | {{ load_test.json : levels.1.requests_per_s : ,.0f }} |
| {{ load_test.json : levels.2.clients : d }} | {{ load_test_before_gateway.json : levels.2.busiest_worker_share : pct|.0f }}% | {{ load_test.json : levels.2.busiest_worker_share : pct|.0f }}% | {{ load_test_before_gateway.json : levels.2.requests_per_s : ,.0f }} | {{ load_test.json : levels.2.requests_per_s : ,.0f }} |
| {{ load_test.json : levels.3.clients : d }} | {{ load_test_before_gateway.json : levels.3.busiest_worker_share : pct|.0f }}% | {{ load_test.json : levels.3.busiest_worker_share : pct|.0f }}% | {{ load_test_before_gateway.json : levels.3.requests_per_s : ,.0f }} | {{ load_test.json : levels.3.requests_per_s : ,.0f }} |

The fix is not free. A single client is now slower, because each request makes one extra stop. At the highest load nothing changed, because both scorers were already busy.

I then killed one scorer while requests kept coming. {{ failover.json : requests_ok : ,d }} requests succeeded and {{ failover.json : requests_failed : d }} failed.

### Step 9: Watch for trouble

A model goes stale when the world changes. So a monitor compares live data with the training data and raises an alert when they differ too much.

![Bar chart: drift score of each user feature](results/charts/drift.png)

| Alert | Count |
|---|---|
| Features too old | {{ monitoring.json : alerts.freshness : d }} |
| Too few events | {{ monitoring.json : alerts.throughput : d }} |
| Data has changed | {{ monitoring.json : alerts.drift : d }} of {{ drift.json : features_checked : d }} features |

These alerts are correct. My live stream is busier than my history, so people see more ads per hour.

### Step 10: Run it on Kubernetes

Last, I ran the scorers and the event generator on a small Kubernetes cluster.

| Check | Result |
|---|---|
| Scorers running | {{ k8s_smoke.json : scorer_pods_ready : d }} |
| Test requests with a valid answer | {{ k8s_smoke.json : scoring.valid_responses : d }} of {{ k8s_smoke.json : scoring.requests : d }} |
| Events that arrived in Kafka | {{ k8s_smoke.json : events_in_kafka : ,d }} of {{ k8s_smoke.json : generator_events_sent : ,d }} |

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

One full run took {{ timings.json : total : min|.0f }} minutes, plus the first image build.

![Bar chart: minutes per stage](results/charts/stage_times.png)

The numbers above are filled in from [results/](results/), not typed by hand. To change the text, edit [docs/README.template.md](docs/README.template.md).
