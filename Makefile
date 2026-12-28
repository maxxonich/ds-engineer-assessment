PY ?= python3

.PHONY: test lint train predict tune notebooks

test:
	cd islands && $(PY) -m pytest -q
	cd regression && $(PY) -m pytest -q
	cd mnist && $(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

train:
	cd regression && $(PY) train.py

predict:
	cd regression && $(PY) predict.py

tune:
	cd regression && $(PY) tune.py

notebooks:
	cd regression && $(PY) -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 analysis.ipynb
