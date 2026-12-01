# Divergence from Motion Diffusion Model
This project is based on MDM, see the [repo](https://github.com/GuyTevet/motion-diffusion-model) or the [paper](https://arxiv.org/abs/2209.14916).

This file documents changes made to train a modified MDM to generate retargeted motion for a [VStone Sota](https://www.vstone.co.jp/products/sota/) robot.

## environment config
Switched from `conda` to `uv` to match HPC cluster requirements.
Dependencies are stated in `pyproject.toml` and pinned in `uv.lock`.
install `uv` on your system and then run `uv sync --locked` in the repo root.

Changed files:
- pyproject.toml
- uv.lock

Ignore previous conda files:
- environment.yml
- cog.yml

## BABEL + AMASS dataset filtering

I filtered AMASS to motions that are relevant for a tabletop robot, based on their action category labels assigned by the BABEL dataset. I additionally filtered motion segments that are too short (<1s) or too long (>9.8s) to match MDM's original limits of 196 frames per segment (MDM samples at 20fps = 9.8s max).

Provided python file documents and performs the dataset filtering, see `prepare/amass/babel_filter.py`.

Changed files:
- `prepare/amass/babel_filter.py`

## Sota motion retargeting

I retargeted the selected subset of BABEL-annotated AMASS motion capture clips using an existing Sota kinematics solver.

Changed files:
- `utils/sota_kinematics.py`: implement existing sota kinematics solver
- `utils/smpl_fk.py`: human forward kinematics for AMASS mocap data
- `prepare/sota_babel/retarget_sota.py`: retargeting BABEL AMASS mocap data to Sota's body model

