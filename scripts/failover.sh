#!/usr/bin/env bash
# Kills one of the two scorers while pipeline/failover_test.py sends requests,
# then starts a replacement. Called by run_all.sh during the live stream.
set -euo pipefail
in_app() { docker compose run --rm -T --no-deps app "$@"; }
in_app rm -f /data/control/failover_started
in_app python -m pipeline.failover_test & TEST=$!
until in_app test -f /data/control/failover_started; do
  kill -0 $TEST 2> /dev/null || { echo "failover test died"; exit 1; }
done
sleep 5
victim=$(docker compose ps -q scorer | head -n 1)
echo "killing scorer ${victim:0:12}"
docker rm -f "$victim"
sleep 5
echo "starting a replacement"
docker compose up -d --no-deps --no-recreate scorer
wait $TEST
