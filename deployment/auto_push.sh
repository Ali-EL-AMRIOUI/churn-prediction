#!/bin/bash
while true; do
    git add .
    git commit -m "Auto commit: $(date)"
    git push origin main
    sleep 300  # toutes les 5 minutes
done