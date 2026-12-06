.PHONY: install run test web docker-run clean

install:
	python -m pip install --no-cache-dir pip==24.3.1
	python -m pip install --no-cache-dir -r requirements.txt

# One-command E2E: synthetic data → chronological eval → outputs/benchmarks.json (<3 min)
run: install
	python -m src.eval.run

test: install
	pytest -q tests/

web: install
	uvicorn src.app:app --host 0.0.0.0 --port 8000

docker-run:
	docker build -t yubi-illiquid .
	docker run --rm -v "$(CURDIR)/outputs:/app/outputs" yubi-illiquid

clean:
	rm -rf outputs/*
