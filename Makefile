.PHONY: install data train test lint format serve docker-build docker-run smoke clean

install:
	pip install -e ".[dev]"

data:
	python scripts/download_data.py

train:
	python -m credit_default.train --config configs/config.yaml

test:
	pytest --cov=credit_default --cov-report=term-missing

lint:
	ruff check . && ruff format --check .

format:
	ruff check --fix . && ruff format .

serve:
	uvicorn credit_default.api:app --reload --port 8000

docker-build:
	docker build -t credit-default-risk:latest .

docker-run:
	docker run --rm -p 8000:8000 credit-default-risk:latest

# Pipeline smoke test on SYNTHETIC data (quality gates are expected to fail; code path only)
smoke:
	python scripts/make_smoke_data.py
	@echo "Set data.path to data/synthetic/credit-card-default.csv in a temp config to use it."

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build *.egg-info
