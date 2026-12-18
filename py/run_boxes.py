"""Aggregate drawn boxes one after the other: python py/run_boxes.py NAME ...  [2026-12-17]"""
import sys

from dashboard.aggregate_box import run

for slug in sys.argv[1:]:
    run(slug)
