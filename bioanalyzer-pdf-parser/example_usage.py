#!/usr/bin/env python
"""
Example usage of the Bioanalyzer PDF Parser.

This script demonstrates how to use the pipeline to extract
electropherogram data from Bioanalyzer PDF reports.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src import BioanalyzerPipeline


def main():
    """Run example extraction."""
    
    # Check for PDF argument
    if len(sys.argv) < 2:
        print("Usage: python example_usage.py <path_to_bioanalyzer_pdf>")
        print("\nExample:")
        print("  python example_usage.py ./examples/hs_dna_report.pdf")
        return
    
    pdf_path = sys.argv[1]
    
    if not Path(pdf_path).exists():
        print(f"Error: File not found: {pdf_path}")
        return
    
    # Initialize the pipeline
    # Set use_vlm=False if you don't have GPU or want faster processing
    print("Initializing pipeline...")
    pipeline = BioanalyzerPipeline(
        use_vlm=True,       # Set to False for regex-only extraction
        use_gpu=True,       # Set to False for CPU-only
        dpi=300,            # Higher = better quality but slower
        x_range=(0, 10380), # Default for HS DNA assay
        y_range=(0, 100),
        verbose=True
    )
    
    # Process the PDF
    print(f"\nProcessing: {pdf_path}\n")
    result = pipeline.process(pdf_path)
    
    # Print summary
    print("\n" + "="*60)
    print("EXTRACTION RESULTS")
    print("="*60)
    
    print(f"\nSamples found: {len(result.samples)}")
    for sample in result.samples:
        conc_str = ""
        if sample.concentration:
            conc_str = f" - {sample.concentration} {sample.concentration_unit or ''}"
        print(f"  [{sample.index}] {sample.name}{conc_str}")
    
    print(f"\nElectropherograms digitized: {len(result.signals)}")
    for signal in result.signals:
        print(f"\n  Sample: {signal.sample_name}")
        print(f"    Data points: {len(signal.x_values)}")
        print(f"    X range: {signal.x_values.min():.1f} - {signal.x_values.max():.1f} {signal.x_unit}")
        print(f"    Y range: {signal.y_values.min():.1f} - {signal.y_values.max():.1f} {signal.y_unit}")
        print(f"    Peaks detected: {len(signal.peaks)}")
        
        if signal.peaks:
            print("    Top peaks:")
            # Sort by height and show top 5
            sorted_peaks = sorted(signal.peaks, key=lambda p: p["height_fu"], reverse=True)[:5]
            for peak in sorted_peaks:
                print(f"      - {peak['position_bp']:.1f} bp (height: {peak['height_fu']:.1f})")
    
    if result.errors:
        print(f"\nWarnings/Errors: {len(result.errors)}")
        for err in result.errors:
            print(f"  - {err}")
    
    # Save outputs
    output_dir = Path("./output")
    output_dir.mkdir(exist_ok=True)
    
    # Save JSON
    json_path = output_dir / "results.json"
    result.save_json(str(json_path))
    print(f"\nSaved JSON: {json_path}")
    
    # Save CSVs
    result.save_csv(str(output_dir))
    print(f"Saved CSVs: {output_dir}/")
    
    # Generate plots
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        
        plot_path = output_dir / "electropherograms.png"
        pipeline.plot_signals(result, str(plot_path))
        print(f"Saved plot: {plot_path}")
        
        if len(result.signals) > 1:
            compare_path = output_dir / "comparison.png"
            pipeline.compare_signals(result, output_path=str(compare_path))
            print(f"Saved comparison: {compare_path}")
    except Exception as e:
        print(f"Could not generate plots: {e}")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
