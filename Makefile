.PHONY: install install-ml run test lint format train benchmark compose-up compose-down

install:
	python -m pip install -e ".[dev]"

install-ml:
	python -m pip install -e ".[ml,dev]"

run:
	uvicorn app.main:app --reload

test:
	pytest --cov=app --cov-report=term-missing

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

train:
	python -m training.train_probe --data data/dataset.csv

benchmark:
	python -m training.benchmark --runs 10

compose-up:
	docker compose up --build

compose-down:
	docker compose down
