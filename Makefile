PYTHON ?= python
STORYBOARD ?= storyboard.json

.PHONY: validate smoke radio keyframes shots music merge-logs film ui test

validate:
	$(PYTHON) -m pipeline.validate $(STORYBOARD)

smoke: validate
	$(PYTHON) -m pipeline.smoke_test

radio: validate
	$(PYTHON) -m pipeline.stage_narration $(STORYBOARD)
	$(PYTHON) -m pipeline.stage_radio_cut $(STORYBOARD)

keyframes: validate
	$(PYTHON) -m pipeline.stage_keyframes $(STORYBOARD)

shots: validate
	$(PYTHON) -m pipeline.stage_shots $(STORYBOARD)

music: validate
	$(PYTHON) -m pipeline.stage_music $(STORYBOARD)

merge-logs:
	$(PYTHON) -m pipeline.merge_logs

film: validate
	$(PYTHON) -m pipeline.run_all $(STORYBOARD)

ui:
	$(PYTHON) -m streamlit run app.py

test:
	$(PYTHON) -m pytest -v