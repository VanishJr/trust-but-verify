.PHONY: data test lint format app notebook verify chrome figures html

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

notebook:
	PLOTLY_RENDERER=plotly_mimetype+png uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.record_timing=False notebooks/analysis.ipynb

verify:
	uv run python scripts/verify_notebook.py

chrome:
	uv run plotly_get_chrome -y

figures:
	uv run python scripts/export_figures.py

html:
	uv run python scripts/export_html.py
