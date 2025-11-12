# Suspect Detection AI - Makefile

.PHONY: help install dev-install test lint format clean docker-build docker-up docker-down demo

help:
	@echo "Suspect Detection AI - Available Commands:"
	@echo "  install      - Install production dependencies"
	@echo "  dev-install  - Install development dependencies"
	@echo "  test         - Run unit tests"
	@echo "  lint         - Run linting checks"
	@echo "  format       - Format code with black and isort"
	@echo "  clean        - Clean up temporary files"
	@echo "  docker-build - Build Docker images"
	@echo "  docker-up    - Start services with Docker Compose"
	@echo "  docker-down  - Stop Docker services"
	@echo "  demo         - Run demo script"

install:
	pip install -r requirements.txt

dev-install:
	pip install -r requirements.txt
	pip install pytest-cov codecov

test:
	pytest tests/ -v

test-cov:
	pytest tests/ --cov=app --cov-report=html --cov-report=term

lint:
	flake8 app/ tests/ --max-line-length=127
	black --check app/ tests/
	isort --check-only app/ tests/

format:
	black app/ tests/
	isort app/ tests/

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache/
	rm -rf htmlcov/
	rm -rf .coverage

docker-build:
	docker-compose build

docker-up:
	docker-compose up --build -d

docker-down:
	docker-compose down

docker-logs:
	docker-compose logs -f

demo:
	python demo/send_demo_frame.py --trigger-flag

demo-normal:
	python demo/send_demo_frame.py --demo-text "Person walking in park"

setup-env:
	cp .env.example .env
	mkdir -p data/flags

run-backend:
	cd app && python main.py

run-frontend:
	streamlit run streamlit_app.py

# Development workflow
dev-setup: setup-env dev-install
	@echo "Development environment ready!"

dev-test: format lint test
	@echo "All checks passed!"