#!/usr/bin/env bash
# Runs the whole pipeline, start to finish. Each stage logs to results/logs/.
#   ./run_all.sh                full size
#   PROFILE=smoke ./run_all.sh  a few minutes, results in results-smoke/
set -euo pipefail
cd "$(dirname "$0")"
export MSYS_NO_PATHCONV=1
export COMPOSE_PROGRESS=quiet
export PROFILE="${PROFILE:-full}"
if [ "$PROFILE" = full ]; then OUT=results; ART=artifacts; else OUT="results-$PROFILE"; ART="$OUT/artifacts"; fi
export RESULTS_HOST="./$OUT" ARTIFACTS_HOST="./$ART"
LOGS="$OUT/logs"
mkdir -p "$LOGS" "$ART/model"
# Old numbers must not survive into a new report. Results from `make k8s` are kept.
for f in history training_data leakage_audit model_metrics feature_impact online_seed generator load_test failover \
         live_evaluation drift monitoring timings data_summary; do rm -f "$OUT/$f.json"; done
rm -f "$LOGS"/[0-9]*.log
echo "stage,seconds" > "$OUT/timings.csv"

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGS/00_run_all.log"; }
job() { # job <log name> <service> <module...>
  local log="$LOGS/$1.log" t0=$SECONDS; local name=$1 service=$2; shift 2
  say "start  $name"
  if ! docker compose run --rm -T --no-deps "$service" python -m "$@" > "$log" 2>&1; then
    say "FAILED $name, last lines of $log:"; tail -n 25 "$log"; return 1
  fi
  echo "$name,$((SECONDS - t0))" >> "$OUT/timings.csv"
  say "done   $name in $((SECONDS - t0)) s"
}
finish() { # always stop what we started, keep the data volume
  local code=$?
  docker compose --profile jobs down --remove-orphans > /dev/null 2>&1 || true
  exit $code
}
trap finish EXIT

say "profile $PROFILE"
say "building images (slow the first time)"
docker build -q -f docker/Dockerfile --target app -t adclick-app:local . > "$LOGS/01_build_app.log" 2>&1 & BUILD=$!
docker build -q -f docker/Dockerfile --target spark -t adclick-spark:local . > "$LOGS/01_build_spark.log" 2>&1
wait $BUILD
T0=$SECONDS
docker compose --profile jobs down --remove-orphans > /dev/null 2>&1

# --- Offline: history, training data, leakage audit, models -------------------
job 02_history app pipeline.generate_history
SPARK_MEM_LIMIT=6g SPARK_DRIVER_MEMORY=4g job 03_training_data spark pipeline.build_training_data
job 04_leakage_audit app pipeline.audit_leakage & AUDIT=$!
job 05_train app pipeline.train
wait $AUDIT
job 06_feature_impact app pipeline.feature_impact

# --- Online: Kafka, Redis, streaming features, live events, scoring -----------
say "starting kafka, redis, two scorers and the gateway"
docker compose up -d --wait kafka redis scorer gateway > "$LOGS/07_services.log" 2>&1
for topic in bids impressions clicks features; do
  docker compose exec -T kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 \
    --create --topic "$topic" --partitions 3 --config retention.ms=7200000 >> "$LOGS/07_services.log" 2>&1
done
job 08_seed_online_store app pipeline.seed_online_store
docker compose run --rm -T --no-deps app sh -c "mkdir -p /data/control && rm -f /data/control/*"
export SPARK_MEM_LIMIT=4g SPARK_DRIVER_MEMORY=2g
job 09_stream_features spark pipeline.stream_features & STREAM=$!
until docker compose run --rm -T --no-deps app test -f /data/control/stream_ready; do
  kill -0 $STREAM 2> /dev/null || { say "stream job died during start-up"; exit 1; }
  sleep 2
done
job 10_monitor app pipeline.monitor & MONITOR=$!
job 11_generate_live app pipeline.generate_live & GENERATOR=$!
sleep "$([ "$PROFILE" = full ] && echo 60 || echo 30)"
job 12_shadow_score app pipeline.shadow_score
job 13_load_test app pipeline.load_test
say "start  14_failover"
./scripts/failover.sh > "$LOGS/14_failover.log" 2>&1 || { say "FAILED 14_failover"; tail -n 25 "$LOGS/14_failover.log"; exit 1; }
say "done   14_failover"
wait $GENERATOR
wait $MONITOR
sleep 10
docker compose run --rm -T --no-deps app touch /data/control/stop_stream
wait $STREAM
docker compose logs --no-color scorer gateway > "$LOGS/14_services.log" 2>&1
docker compose stop kafka redis scorer gateway > /dev/null 2>&1

# --- Report -------------------------------------------------------------------
job 15_evaluate_live spark pipeline.evaluate_live
job 16_summarise_data app pipeline.summarise_data
echo "total,$((SECONDS - T0))" >> "$OUT/timings.csv"
docker run --rm -v "$PWD:/src" -w /src -e PYTHONPATH=/src adclick-app:local python -m pipeline.pack_timings "$OUT"
if [ "$PROFILE" = full ]; then
  docker run --rm -v "$PWD:/src" -w /src -e PYTHONPATH=/src adclick-app:local sh -c \
    "python -m pipeline.make_charts && python -m pipeline.make_animations && python -m pipeline.render_readme && python verify_claims.py" 2>&1 | tee "$LOGS/16_report.log"
fi
say "finished in $((SECONDS - T0)) s, results are in $OUT/"
