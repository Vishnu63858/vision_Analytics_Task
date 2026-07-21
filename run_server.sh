#!/usr/bin/env bash
# Detached launcher for the visionAnalytics dashboard API on port 8090.
cd /home/ajuservvm/Vishnu/Vision_Analytics_Task || exit 1
exec env PORT=8090 HOST=0.0.0.0 .venv/bin/python -m src.api
