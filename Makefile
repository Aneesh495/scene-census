SHELL := /bin/bash
PY := .venv/bin/python
SC := .venv/bin/scene-census
SOURCE := $(shell git rev-parse HEAD)
CAMPAIGN ?= runs/acceptance
CORPUS := data/coco-pilot
DATA := --corpus $(CORPUS) --manifest $(CORPUS)/manifest.json

.PHONY: bootstrap demo test acceptance verify browser release
bootstrap:
	./tools/bootstrap.sh
demo:
	$(SC) demo --output runs/demo --source $(SOURCE)
test:
	$(PY) -m unittest discover -s tests -v
acceptance:
	$(SC) acceptance --output $(CAMPAIGN) --source $(SOURCE) $(DATA)
verify:
	$(SC) verify $(CAMPAIGN) --source $(SOURCE) $(DATA) --negatives
browser:
	$(PY) tools/browser_proof.py $(CAMPAIGN) $(CAMPAIGN)/browser --cli $(SC)
release:
	./tools/release.sh $(CAMPAIGN) dist
