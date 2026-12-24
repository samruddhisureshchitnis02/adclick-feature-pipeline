#!/usr/bin/env bash
# Creates a kind cluster, deploys the scorers, gateway and generator, checks them, saves
# results/k8s_smoke.json, then deletes the cluster (KEEP=1 keeps it).
# Uses its own kubeconfig, so your ~/.kube/config is not touched.
set -euo pipefail
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
KIND_VERSION=v0.26.0
NODE=kindest/node:v1.31.4
mkdir -p .bin results/logs
case "$(uname -s)" in
  MINGW* | MSYS*) KIND=.bin/kind-windows.exe; ASSET=kind-windows-amd64 ;;
  Darwin) KIND=.bin/kind-darwin; ASSET=kind-darwin-$(uname -m | sed 's/x86_64/amd64/') ;;
  *) KIND=.bin/kind-linux; ASSET=kind-linux-amd64 ;;
esac
if [ ! -x "$KIND" ]; then
  base="https://github.com/kubernetes-sigs/kind/releases/download/$KIND_VERSION/$ASSET"
  curl -fsSL -o "$KIND.tmp" "$base"
  want=$(curl -fsSL "$base.sha256sum" | cut -d' ' -f1)
  got=$(sha256sum "$KIND.tmp" | cut -d' ' -f1)
  [ "$want" = "$got" ] || { echo "kind checksum mismatch"; exit 1; }
  mv "$KIND.tmp" "$KIND"; chmod +x "$KIND"
fi
export KUBECONFIG=.bin/kubeconfig
[ -f artifacts/model/model.pt ] || { echo "no trained model, run make all first"; exit 1; }
trap '[ "${KEEP:-0}" = 1 ] || $KIND delete cluster --name adclick' EXIT

T0=$SECONDS
$KIND create cluster --name adclick --image "$NODE" --wait 120s
# Only the local image is copied in. The node pulls the public Redis and Kafka images.
$KIND load docker-image adclick-app:local --name adclick
kubectl apply -f k8s/00-dependencies.yaml
kubectl -n adclick create configmap ctr-model --from-file=artifacts/model/model.pt --from-file=artifacts/model/model.json
kubectl -n adclick rollout status deployment/redis deployment/kafka --timeout=240s
kubectl -n adclick create configmap gateway-conf --from-file=default.conf.template=docker/nginx/gateway.conf.template
kubectl apply -f k8s/10-scorer.yaml -f k8s/15-gateway.yaml -f k8s/20-generator.yaml
kubectl -n adclick rollout status deployment/scorer deployment/gateway --timeout=180s
kubectl -n adclick wait --for=condition=complete job/event-generator --timeout=240s
READY=$((SECONDS - T0))
GEN=$(kubectl -n adclick logs job/event-generator | tail -1)
echo "$GEN"
# One connection, 200 requests: the gateway must still use both pods.
SCORE=$(kubectl -n adclick exec deploy/scorer -- python -c '
import http.client, json
from collections import Counter
body = dict(user_id=1, ad_id=2, campaign_id=3, category_id=4, publisher_id=5, device_id=0, geo_id=1)
conn, ok, pods = http.client.HTTPConnection("gateway", 8080, timeout=5), 0, Counter()
for _ in range(200):
    conn.request("POST", "/score", json.dumps(body), {"content-type": "application/json"})
    r = json.loads(conn.getresponse().read())
    ok += 0 < r["click_probability"] < 1
    pods[r["worker"]] += 1
print(json.dumps({"requests": 200, "valid_responses": ok, "pods_used": len(pods), "busiest_pod_share": max(pods.values()) / 200}))')
OFFSETS=$(kubectl -n adclick exec deploy/kafka -- sh -c 'for t in bids impressions clicks; do /opt/kafka/bin/kafka-get-offsets.sh --bootstrap-server localhost:9092 --topic $t; done' | awk -F: '{s+=$3} END {print s}')
SENT=$(echo "$GEN" | sed -E "s/.*'events_sent': ([0-9]+).*/\1/")
PODS=$(kubectl -n adclick get deploy scorer -o jsonpath='{.status.readyReplicas}')
kubectl -n adclick get pods
cat > results/k8s_smoke.json <<J
{
  "cluster": "kind", "node_image": "$NODE", "scorer_pods_ready": $PODS,
  "seconds_to_ready_and_generated": $READY,
  "generator_events_sent": $SENT, "events_in_kafka": $OFFSETS, "scoring": $SCORE
}
J
cat results/k8s_smoke.json
[ "$SENT" = "$OFFSETS" ] || { echo "event count mismatch"; exit 1; }
