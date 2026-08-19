PYTHON ?= python3
VENV_DIR ?= .venv
VENV_PY := $(VENV_DIR)/bin/python
VENV_PIP := $(VENV_DIR)/bin/pip

ZIP_NAME ?= Uzoamaka_Anuforo_008473849_Assignment1.zip
REPORT_FILE ?= CSE_5120 Assignment_1 DACs Classification.docx

PACKAGE_FILES := DACs_classification.py evaluation.py requirements.txt Makefile disadvantaged_communities.csv "$(REPORT_FILE)"
GENERATED_FILES := SvmClassifier.sav RfClassifier.sav

.PHONY: help .venv install train eval eval-svm eval-rf pipeline package clean clean-env clean-environment

help:
	@echo "Available targets:"
	@echo "  make .venv            Create virtual environment and install requirements"
	@echo "  make train            Train SVM and Random Forest models"
	@echo "  make eval             Evaluate both saved models"
	@echo "  make eval-svm         Evaluate the saved SVM model"
	@echo "  make eval-rf          Evaluate the saved Random Forest model"
	@echo "  make pipeline         Create venv, train, then evaluate"
	@echo "  make package          Build submission zip"
	@echo "  make clean            Remove generated model and cache files"
	@echo "  make clean-env        Remove generated files and the virtual environment"

$(VENV_DIR)/.installed: requirements.txt
	$(PYTHON) -m venv $(VENV_DIR)
	$(VENV_PIP) install --upgrade pip
	$(VENV_PIP) install -r requirements.txt
	@touch $(VENV_DIR)/.installed

.venv: $(VENV_DIR)/.installed

install: .venv

train: .venv
	$(VENV_PY) DACs_classification.py

eval: .venv
	$(VENV_PY) evaluation.py --model all

eval-svm: .venv
	$(VENV_PY) evaluation.py --model svm

eval-rf: .venv
	$(VENV_PY) evaluation.py --model rf

pipeline: train eval

package: .venv
	zip -j "$(ZIP_NAME)" DACs_classification.py evaluation.py requirements.txt Makefile disadvantaged_communities.csv "$(REPORT_FILE)" SvmClassifier.sav RfClassifier.sav

clean:
	rm -f $(GENERATED_FILES)
	rm -rf __pycache__ .pytest_cache
	find . -type d -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true

clean-env clean-environment: clean
	rm -rf $(VENV_DIR)
