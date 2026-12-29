#!/bin/sh
# Runs every experiment of the paper and writes all figures to the experiment folders.
# The timed runs of planted/runme.py need the machine to themselves.
set -e
cd "$(dirname "$0")"
for d in quadratic cournot planted; do
    python "$d/runme.py" run
    python "$d/runme.py" plot
done
