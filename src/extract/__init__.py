"""
EEG Preprocessing Extraction Package

This package provides a complete Python implementation of the MATLAB EEG preprocessing
pipeline for adaptive control experiments, using MNE-Python.

Subpackages:
------------
eeg: EEG preprocessing modules

Modules in extract.eeg:
-----------------------
loading: BIDS data loading and validation
events: Complex SXXX event coding system
preprocessing: Core preprocessing pipeline
artifacts: Advanced artifact removal and ICA
epoching: Final processing and epoch extraction
utils: Checkpoint system and utilities
"""

__version__ = "1.0.0"
__author__ = "Julius Kricheldorff, Julia Ficke"
