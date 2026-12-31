# configs

This directory contains all YAML configuration files for LM-ContextProbe.

Canonical path: configs/

Files:
- `main_config.yaml` — main pipeline configuration
- `summary_config.yaml` — input summary configuration
- `training_config.yaml` — training pipeline configuration
- `reasoning_config.yaml` — reasoning track reasoning configuration
- `backbone_config.yaml` — one model for all three tracks; `scripts/make_backbone_configs.py` writes the tracks' configs from it
- `adaptation_config.yaml` — Track 2 (adaptation) configuration: scorer, context-swap pairs and folds, data
