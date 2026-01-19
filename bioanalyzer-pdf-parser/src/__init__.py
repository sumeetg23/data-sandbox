"""
Bioanalyzer PDF Parser

A hybrid LLM + image processing pipeline for extracting electropherogram data
from Agilent Bioanalyzer PDF reports.
"""

from .pdf_processor import PDFProcessor
from .sample_extractor import SampleExtractor
from .trace_digitizer import TraceDigitizer
from .pipeline import BioanalyzerPipeline

__version__ = "0.1.0"
__all__ = ["PDFProcessor", "SampleExtractor", "TraceDigitizer", "BioanalyzerPipeline"]
