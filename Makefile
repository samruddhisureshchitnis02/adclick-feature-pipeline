SHELL := /bin/bash
SPARK := docker run --rm -v "$(CURDIR):/src" -w /src -e PYTHONPATH=/src -e SPARK_DRIVER_MEMORY=1g adclick-spark:local

.PHONY: all smoke build test lint report verify k8s clean

all:        ## everything, full size, writes results/ and README.md
	./run_all.sh

smoke:      ## same steps, tiny sizes, writes to results-smoke/
	PROFILE=smoke ./run_all.sh

build:
	docker build -f docker/Dockerfile --target app -t adclick-app:local .
	docker build -f docker/Dockerfile --target spark -t adclick-spark:local .

test:
	$(SPARK) pytest -p no:cacheprovider

lint:
	$(SPARK) sh -c "ruff check --no-cache . && mypy --cache-dir=/tmp/mypy adclick pipeline serving"

report:     ## rebuild charts and README from saved results
	$(SPARK) sh -c "python -m pipeline.make_charts && python -m pipeline.make_animations && python -m pipeline.render_readme"

verify:     ## check every README number against results/
	$(SPARK) python verify_claims.py

k8s:        ## scorer and generator on a local kind cluster
	mkdir -p results/logs && set -o pipefail && ./scripts/k8s_smoke.sh 2>&1 | tee results/logs/17_k8s.log

clean:      ## remove containers and this project's data volume
	docker compose --profile jobs down -v --remove-orphans
