.PHONY: data test lint format app

data:
	uv run python -m trust_but_verify.build

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check .

format:
	uv run ruff format . && uv run ruff check --fix .

app:
	uv run streamlit run app/streamlit_app.py
