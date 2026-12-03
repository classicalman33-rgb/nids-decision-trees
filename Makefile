.PHONY: install data test all
install:
	pip install -r requirements.txt
data:
	python scripts/download_data.py
test:
	pytest -q
all: data
	bash scripts/run_all.sh
