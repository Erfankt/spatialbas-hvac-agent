"""Spatially aware HVAC/BAS anomaly detection — core library.

Modules
-------
data_loader        Load CSVs into the canonical schema (column mapping, parsing).
validation         Data-quality checks and a structured validation report.
preprocessing      Documented cleaning and feature construction (no silent imputation).
baseline           Transparent statistical baseline (rolling z-score).
explainers         Data for the animated step-by-step method players.
layout             Clickable building model (fictional sample layout or schematic).
seasonal           Fourier seasonal baseline (daily/weekly routine) + FFT spectrum.
isolation_forest   Unsupervised ML detector (scikit-learn Isolation Forest).
evaluation         Method comparison, episodes, threshold sensitivity, injection tests.
explain            Worked-example math for the dashboard's "How it works" tab.

An "anomaly" throughout this package means an unusual data pattern —
not proof of equipment failure, and not a diagnosis of its cause.
"""

__version__ = "0.1.0"
