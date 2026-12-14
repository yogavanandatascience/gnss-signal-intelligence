.PHONY: pipeline preprocess features etl ml dl evaluate api dashboard test

pipeline:
	python pipeline.py

preprocess:
	python -m src.preprocessing

features:
	python -m src.feature_engineering

etl:
	python -m src.etl

ml:
	python -m src.train_ml

dl:
	python -m src.train_dl

evaluate:
	python -m src.evaluation

api:
	python -m uvicorn src.api:app --host 127.0.0.1 --port 8000

dashboard:
	python -m streamlit run dashboard.py

test:
	python -m pytest tests/ -v
