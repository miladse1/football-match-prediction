"""Benchmark harness for the deployed Lambda inference functions.

Pure, testable building blocks (statistics, CloudWatch log parsing and joining, cost
arithmetic, scheduling, sanitising) live in their own modules; ``run.py`` drives AWS
and ``report.py`` turns the saved raw data into tables and charts.
"""
