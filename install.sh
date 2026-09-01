#!/usr/bin/env bash
set -e
python3 -m venv venv
venv/bin/python -m pip install --upgrade pip
venv/bin/python -m pip install git+https://github.com/TomSiegl/MedViT-Package.git@c22fcf223f2a5521fdc6f3f0e9ae70e101970263
venv/bin/python -m pip install -r requirements.txt
