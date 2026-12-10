#!/bin/bash
# On the login node: push results that jobs committed locally while their node had no internet.
cd /scratch/$USER/wsfinal-results && git pull -q --rebase origin main && git push -q origin main && echo "wsfinal-results pushed"
