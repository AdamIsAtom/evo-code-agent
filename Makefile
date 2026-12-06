.PHONY: test build-sandbox eval eval-docker evolve
test:
	pytest -q tests/
build-sandbox:
	docker build -t evo-sandbox:latest -f docker/Dockerfile .
eval:
	NO_PROXY=localhost,127.0.0.1 python eval/run_eval.py --policy configs/policy_v1_32b.yaml --tag v1_32b_20
eval-docker:
	EVO_SANDBOX_BACKEND=docker NO_PROXY=localhost,127.0.0.1 python eval/run_eval.py --policy configs/policy_v1_32b.yaml --tag v1_32b_docker
evolve:
	NO_PROXY=localhost,127.0.0.1 python evolution/evolve.py --start-tag v0 --rounds 2
