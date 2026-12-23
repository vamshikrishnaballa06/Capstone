.PHONY: raw process test
raw:
	python src/generate_data.py

process:
	python src/build_part_a.py

test:
	python -m pytest -q
