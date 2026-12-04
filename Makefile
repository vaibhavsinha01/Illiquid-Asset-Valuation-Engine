
.PHONY: build run test clean install

IMAGE_NAME = illiquid-valuation
CONTAINER_NAME = illiquid-valuation-run

# Build Docker image
build:
	docker build -t $(IMAGE_NAME) .

# Run project inside Docker
run: build
	docker run --rm \
		-v "$(CURDIR)/outputs:/app/outputs" \
		$(IMAGE_NAME)

# Run tests locally
test:
	pytest -v

# Install dependencies locally
install:
	pip install -r requirements.txt

# Remove generated outputs
clean:
	rm -rf outputs/*
