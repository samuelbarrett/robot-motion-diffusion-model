# Divergence from Motion Diffusion Model
This project is based on MDM, see the [repo](https://github.com/GuyTevet/motion-diffusion-model) or the [paper](https://arxiv.org/abs/2209.14916).

This file documents changes made to train a modified MDM to generate retargeted motion for a [VStone Sota](https://www.vstone.co.jp/products/sota/) robot.

## environment config
Switched from `conda` to `uv` to match HPC cluster requirements.
Dependencies are stated in `pyproject.toml` and pinned in `uv.lock`
install `uv` on your system and then run `uv sync --locked`

Changed files:
- pyproject.toml
- uv.lock

Ignore previous conda files:
- environment.yml
- cog.yml

## BABEL / AMASS dataset

I filtered AMASS to motions that are relevant for a tabletop robot, i.e., take a subset of the 211 sequence-level action categories represented by AMASS mocap data and labelled by BABEL.

Changed files:
- prepare/amass/babel_filter.py

