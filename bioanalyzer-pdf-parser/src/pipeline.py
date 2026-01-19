"""
Bioanalyzer Pipeline Module

Orchestrates the complete three-pass extraction pipeline.
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from .pdf_processor import PDFProcessor, PDFDocument
from .sample_extractor import SampleExtractor, Sample
from .trace_digitizer import TraceDigitizer, ElectropherogramSignal


@dataclass
class PipelineResult:
    """Contains all results from the extraction pipeline."""
    pdf_path: str
    samples: List[Sample]
    signals: List[ElectropherogramSignal]
    extraction_date: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "pdf_path": self.pdf_path,
            "extraction_date": self.extraction_date,
            "samples": [
                {
                    "name": s.name,
                    "index": s.index,
                    "concentration": s.concentration,
                    "concentration_unit": s.concentration_unit,
                    "size": s.size,
                    "size_unit": s.size_unit,
                    "rin": s.rin,
                    "electropherogram_page": s.electropherogram_page,
                    "metadata": s.metadata
                }
                for s in self.samples
            ],
            "signals": [s.to_dict() for s in self.signals],
            "metadata": self.metadata,
            "errors": self.errors
        }
    
    def save_json(self, output_path: str):
        """Save results to JSON file."""
        with open(output_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def save_csv(self, output_dir: str):
        """
        Save results to CSV files.
        
        Creates:
        - samples.csv: Sample metadata
        - signals/: Folder with one CSV per signal
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save sample metadata
        sample_data = []
        for s in self.samples:
            sample_data.append({
                "name": s.name,
                "index": s.index,
                "concentration": s.concentration,
                "concentration_unit": s.concentration_unit,
                "size": s.size,
                "size_unit": s.size_unit,
                "rin": s.rin,
                "electropherogram_page": s.electropherogram_page
            })
        
        pd.DataFrame(sample_data).to_csv(output_dir / "samples.csv", index=False)
        
        # Save signals
        signals_dir = output_dir / "signals"
        signals_dir.mkdir(exist_ok=True)
        
        for sig in self.signals:
            safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in sig.sample_name)
            df = pd.DataFrame({
                "bp": sig.x_values,
                "fluorescence": sig.y_values
            })
            df.to_csv(signals_dir / f"{safe_name}.csv", index=False)
        
        # Save peaks summary
        peaks_data = []
        for sig in self.signals:
            for peak in sig.peaks:
                peaks_data.append({
                    "sample_name": sig.sample_name,
                    **peak
                })
        
        if peaks_data:
            pd.DataFrame(peaks_data).to_csv(output_dir / "peaks.csv", index=False)


class BioanalyzerPipeline:
    """
    Complete pipeline for extracting data from Bioanalyzer PDF reports.
    
    Three-pass extraction:
    1. Parse PDF layout → get text blocks + figures
    2. Extract sample names (from table OR nearby text)
    3. Convert each trace image → signal array (bp vs fluorescence)
    """
    
    def __init__(
        self,
        use_vlm: bool = True,
        use_gpu: bool = True,
        dpi: int = 300,
        x_range: tuple = (0, 10380),  # HS DNA default
        y_range: tuple = (0, 100),
        verbose: bool = True
    ):
        """
        Initialize the pipeline.
        
        Args:
            use_vlm: Whether to use vision-language model for extraction
            use_gpu: Whether to use GPU for model inference
            dpi: DPI for PDF to image conversion
            x_range: Default x-axis range for electropherograms
            y_range: Default y-axis range for electropherograms
            verbose: Whether to print progress messages
        """
        self.use_vlm = use_vlm
        self.use_gpu = use_gpu
        self.dpi = dpi
        self.x_range = x_range
        self.y_range = y_range
        self.verbose = verbose
        
        # Initialize components
        self.pdf_processor = PDFProcessor(dpi=dpi, use_gpu=use_gpu)
        self.sample_extractor = SampleExtractor(self.pdf_processor)
        self.trace_digitizer = TraceDigitizer(
            default_x_range=x_range,
            default_y_range=y_range
        )
    
    def process(self, pdf_path: str) -> PipelineResult:
        """
        Process a Bioanalyzer PDF and extract all data.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            PipelineResult with samples and signals
        """
        errors = []
        
        # Pass 1: Parse PDF layout
        if self.verbose:
            print(f"Pass 1: Loading PDF and extracting layout...")
        
        document = self.pdf_processor.load_pdf(pdf_path)
        
        if self.verbose:
            print(f"  Loaded {document.num_pages} pages")
        
        # Pass 2: Extract sample names
        if self.verbose:
            print(f"Pass 2: Extracting sample names...")
        
        try:
            samples = self.sample_extractor.extract_samples(
                document, 
                use_vlm=self.use_vlm
            )
        except Exception as e:
            errors.append(f"Sample extraction error: {str(e)}")
            samples = []
        
        if self.verbose:
            print(f"  Found {len(samples)} samples")
            for s in samples:
                print(f"    - {s.name}")
        
        # Pass 3: Digitize electropherograms
        if self.verbose:
            print(f"Pass 3: Digitizing electropherograms...")
        
        signals = []
        
        # If we have samples with matched electropherograms, use those
        samples_with_traces = [s for s in samples if s.electropherogram_bbox is not None]
        
        if samples_with_traces:
            for sample in tqdm(samples_with_traces, disable=not self.verbose):
                try:
                    page = document.pages[sample.electropherogram_page - 1]
                    trace_image = self.pdf_processor.crop_region(
                        page, 
                        sample.electropherogram_bbox
                    )
                    
                    signal = self.trace_digitizer.digitize(
                        trace_image,
                        sample_name=sample.name,
                        x_range=self.x_range,
                        y_range=self.y_range
                    )
                    signals.append(signal)
                    
                except Exception as e:
                    errors.append(f"Digitization error for {sample.name}: {str(e)}")
        
        else:
            # No matched samples - try to extract all figure regions
            if self.verbose:
                print("  No pre-matched traces, scanning all pages...")
            
            for page in document.pages:
                regions = self.pdf_processor.extract_figure_regions(page)
                
                for i, region in enumerate(regions):
                    try:
                        trace_image = self.pdf_processor.crop_region(
                            page, 
                            region["bbox"]
                        )
                        
                        # Try to find a sample name for this region
                        sample_name = f"Page{page.page_number}_Trace{i+1}"
                        if i < len(samples):
                            sample_name = samples[i].name
                        
                        signal = self.trace_digitizer.digitize(
                            trace_image,
                            sample_name=sample_name,
                            x_range=self.x_range,
                            y_range=self.y_range
                        )
                        signals.append(signal)
                        
                    except Exception as e:
                        errors.append(
                            f"Digitization error for page {page.page_number}, "
                            f"region {i}: {str(e)}"
                        )
        
        if self.verbose:
            print(f"  Digitized {len(signals)} traces")
        
        return PipelineResult(
            pdf_path=pdf_path,
            samples=samples,
            signals=signals,
            extraction_date=datetime.now().isoformat(),
            metadata={
                "num_pages": document.num_pages,
                "dpi": self.dpi,
                "used_vlm": self.use_vlm,
                "x_range": self.x_range,
                "y_range": self.y_range
            },
            errors=errors
        )
    
    def plot_signals(
        self,
        result: PipelineResult,
        output_path: Optional[str] = None,
        figsize: tuple = (12, 8),
        normalize: bool = False
    ) -> plt.Figure:
        """
        Plot all extracted electropherograms.
        
        Args:
            result: PipelineResult object
            output_path: Optional path to save the figure
            figsize: Figure size
            normalize: Whether to normalize signals
            
        Returns:
            matplotlib Figure object
        """
        n_signals = len(result.signals)
        if n_signals == 0:
            raise ValueError("No signals to plot")
        
        # Create subplots
        fig, axes = plt.subplots(
            n_signals, 1, 
            figsize=(figsize[0], figsize[1] * n_signals / 4),
            sharex=True
        )
        
        if n_signals == 1:
            axes = [axes]
        
        for ax, signal in zip(axes, result.signals):
            y_values = signal.y_values
            if normalize:
                y_values = (y_values - y_values.min()) / (y_values.max() - y_values.min())
            
            ax.plot(signal.x_values, y_values, 'b-', linewidth=0.8)
            ax.set_ylabel(signal.y_unit)
            ax.set_title(signal.sample_name)
            
            # Mark peaks
            for peak in signal.peaks:
                ax.axvline(
                    peak["position_bp"], 
                    color='r', 
                    linestyle='--', 
                    alpha=0.5,
                    linewidth=0.5
                )
        
        axes[-1].set_xlabel(f"Size ({result.signals[0].x_unit})")
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def compare_signals(
        self,
        result: PipelineResult,
        sample_names: Optional[List[str]] = None,
        output_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot multiple signals overlaid for comparison.
        
        Args:
            result: PipelineResult object
            sample_names: Optional list of sample names to include
            output_path: Optional path to save the figure
            
        Returns:
            matplotlib Figure object
        """
        signals = result.signals
        
        if sample_names:
            signals = [s for s in signals if s.sample_name in sample_names]
        
        if not signals:
            raise ValueError("No signals to compare")
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(signals)))
        
        for signal, color in zip(signals, colors):
            # Normalize for comparison
            y_norm = (signal.y_values - signal.y_values.min()) 
            y_norm = y_norm / y_norm.max()
            
            ax.plot(
                signal.x_values, 
                y_norm, 
                color=color, 
                linewidth=0.8,
                label=signal.sample_name
            )
        
        ax.set_xlabel(f"Size ({signals[0].x_unit})")
        ax.set_ylabel("Normalized Fluorescence")
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.set_title("Electropherogram Comparison")
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
        
        return fig


def main():
    """CLI entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Extract electropherogram data from Bioanalyzer PDF reports"
    )
    parser.add_argument(
        "pdf_path",
        help="Path to the Bioanalyzer PDF file"
    )
    parser.add_argument(
        "-o", "--output",
        default="./output",
        help="Output directory for extracted data"
    )
    parser.add_argument(
        "--no-vlm",
        action="store_true",
        help="Disable vision-language model (use regex only)"
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Use CPU only (no GPU)"
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI for PDF conversion (default: 300)"
    )
    parser.add_argument(
        "--x-min",
        type=float,
        default=0,
        help="Minimum x-axis value (bp)"
    )
    parser.add_argument(
        "--x-max",
        type=float,
        default=10380,
        help="Maximum x-axis value (bp)"
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate plot of extracted signals"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Save results as JSON"
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Save results as CSV files"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize pipeline
    pipeline = BioanalyzerPipeline(
        use_vlm=not args.no_vlm,
        use_gpu=not args.cpu,
        dpi=args.dpi,
        x_range=(args.x_min, args.x_max)
    )
    
    # Process PDF
    result = pipeline.process(args.pdf_path)
    
    # Save outputs
    if args.json or (not args.json and not args.csv):
        result.save_json(output_dir / "results.json")
        print(f"Saved JSON to {output_dir / 'results.json'}")
    
    if args.csv:
        result.save_csv(output_dir)
        print(f"Saved CSV files to {output_dir}")
    
    if args.plot:
        plot_path = output_dir / "electropherograms.png"
        pipeline.plot_signals(result, str(plot_path))
        print(f"Saved plot to {plot_path}")
    
    # Print summary
    print(f"\nExtraction complete!")
    print(f"  Samples found: {len(result.samples)}")
    print(f"  Traces digitized: {len(result.signals)}")
    if result.errors:
        print(f"  Errors: {len(result.errors)}")
        for err in result.errors:
            print(f"    - {err}")


if __name__ == "__main__":
    main()
