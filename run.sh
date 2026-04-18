#!/bin/bash
# Run the radiology API server
source ~/medgemma_env/bin/activate
cd /home/ain479/scratch/CT-RATE/radiology-api
pip install fastapi uvicorn python-multipart --quiet
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
