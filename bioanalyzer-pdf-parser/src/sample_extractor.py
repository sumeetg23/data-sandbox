"""
Sample Extractor Module

Extracts sample names and metadata from Bioanalyzer PDF pages.
Uses VLM for intelligent extraction and fallback regex patterns.
"""

import re
import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .pdf_processor import PDFProcessor, PDFDocument, PageLayout


@dataclass
class Sample:
    """Represents a sample extracted from the Bioanalyzer report."""
    name: str
    index: int  # Order in the report
    concentration: Optional[float] = None
    concentration_unit: Optional[str] = None
    size: Optional[float] = None
    size_unit: Optional[str] = None
    rin: Optional[float] = None  # RNA Integrity Number (for RNA assays)
    ratio_28s_18s: Optional[float] = None  # For RNA assays
    electropherogram_bbox: Optional[Tuple[int, int, int, int]] = None
    electropherogram_page: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class SampleExtractor:
    """
    Extracts sample names and metadata from Bioanalyzer PDF reports.
    
    Uses a combination of:
    1. VLM (Qwen2-VL) for intelligent table/text extraction
    2. Regex patterns as fallback for common formats
    3. Spatial analysis to match samples with electropherograms
    """
    
    # Common patterns for sample names in Bioanalyzer reports
    SAMPLE_PATTERNS = [
        r"Sample\s*(\d+)\s*[:\-]?\s*([A-Za-z0-9_\-\.]+)",
        r"([A-Za-z0-9_\-\.]+)\s+\d+\.?\d*\s*(ng/[μu]L|pg/[μu]L)",
        r"Ladder",
        r"(?:Well|Lane)\s*([A-H]?\d{1,2})\s*[:\-]?\s*([A-Za-z0-9_\-\.]+)?",
    ]
    
    # Patterns for concentration values
    CONCENTRATION_PATTERN = r"(\d+\.?\d*)\s*(ng/[μu]L|pg/[μu]L|ng/ml|pg/ml)"
    
    # Patterns for size values
    SIZE_PATTERN = r"(\d+\.?\d*)\s*(bp|kb|nt)"
    
    def __init__(self, pdf_processor: Optional[PDFProcessor] = None):
        """
        Initialize the sample extractor.
        
        Args:
            pdf_processor: PDFProcessor instance for VLM access
        """
        self.pdf_processor = pdf_processor or PDFProcessor()
    
    def extract_samples(
        self, 
        document: PDFDocument,
        use_vlm: bool = True
    ) -> List[Sample]:
        """
        Extract all samples from a Bioanalyzer PDF document.
        
        Args:
            document: PDFDocument object
            use_vlm: Whether to use VLM for extraction
            
        Returns:
            List of Sample objects
        """
        samples = []
        
        # First pass: Extract from tables (usually on first page)
        table_samples = self._extract_from_tables(document, use_vlm)
        
        # Second pass: Extract from text blocks
        text_samples = self._extract_from_text_blocks(document)
        
        # Merge results, preferring VLM results
        samples = self._merge_samples(table_samples, text_samples)
        
        # Third pass: Match samples with electropherogram positions
        samples = self._match_samples_to_electropherograms(document, samples)
        
        return samples
    
    def _extract_from_tables(
        self, 
        document: PDFDocument,
        use_vlm: bool = True
    ) -> List[Sample]:
        """
        Extract samples from table data using VLM.
        
        Args:
            document: PDFDocument object
            use_vlm: Whether to use VLM
            
        Returns:
            List of samples extracted from tables
        """
        samples = []
        
        if not use_vlm:
            return samples
        
        # Analyze first few pages for summary tables
        for page in document.pages[:2]:
            prompt = """Look at this Bioanalyzer report page. 
            
If there is a sample summary table, extract ALL samples with their information.

Return a JSON object with this exact structure:
{
    "has_sample_table": true/false,
    "samples": [
        {
            "index": 1,
            "name": "sample name",
            "concentration": 123.4,
            "concentration_unit": "ng/μL",
            "size": 500,
            "size_unit": "bp"
        }
    ]
}

Include the ladder if present. Return ONLY valid JSON."""
            
            try:
                result = self.pdf_processor.analyze_page_with_vlm(page, prompt)
                parsed = self._parse_vlm_response(result["raw_response"])
                
                if parsed and parsed.get("has_sample_table"):
                    for s in parsed.get("samples", []):
                        sample = Sample(
                            name=s.get("name", f"Sample_{s.get('index', 0)}"),
                            index=s.get("index", len(samples)),
                            concentration=s.get("concentration"),
                            concentration_unit=s.get("concentration_unit"),
                            size=s.get("size"),
                            size_unit=s.get("size_unit"),
                            rin=s.get("rin"),
                            metadata={"source": "vlm_table", "page": page.page_number}
                        )
                        samples.append(sample)
            except Exception as e:
                print(f"VLM extraction failed for page {page.page_number}: {e}")
                continue
        
        return samples
    
    def _extract_from_text_blocks(self, document: PDFDocument) -> List[Sample]:
        """
        Extract samples using regex patterns on text blocks.
        
        Args:
            document: PDFDocument object
            
        Returns:
            List of samples extracted from text
        """
        samples = []
        seen_names = set()
        
        for page in document.pages:
            for block in page.text_blocks:
                if block["type"] != "text":
                    continue
                
                text = block["text"]
                
                # Try each pattern
                for pattern in self.SAMPLE_PATTERNS:
                    matches = re.finditer(pattern, text, re.IGNORECASE)
                    for match in matches:
                        # Extract sample name from match groups
                        groups = match.groups()
                        if len(groups) >= 2 and groups[1]:
                            name = groups[1].strip()
                        elif len(groups) >= 1:
                            name = groups[0].strip() if groups[0] else match.group(0)
                        else:
                            name = match.group(0).strip()
                        
                        if name and name not in seen_names:
                            seen_names.add(name)
                            
                            # Try to extract concentration
                            conc_match = re.search(
                                self.CONCENTRATION_PATTERN, 
                                text[match.end():match.end()+50]
                            )
                            concentration = None
                            conc_unit = None
                            if conc_match:
                                concentration = float(conc_match.group(1))
                                conc_unit = conc_match.group(2)
                            
                            sample = Sample(
                                name=name,
                                index=len(samples),
                                concentration=concentration,
                                concentration_unit=conc_unit,
                                metadata={
                                    "source": "regex",
                                    "page": page.page_number,
                                    "bbox": block["bbox"]
                                }
                            )
                            samples.append(sample)
        
        return samples
    
    def _merge_samples(
        self, 
        vlm_samples: List[Sample], 
        text_samples: List[Sample]
    ) -> List[Sample]:
        """
        Merge samples from VLM and text extraction, removing duplicates.
        
        VLM results are preferred as they typically have more complete information.
        
        Args:
            vlm_samples: Samples from VLM extraction
            text_samples: Samples from regex extraction
            
        Returns:
            Merged list of samples
        """
        if not vlm_samples:
            return text_samples
        
        if not text_samples:
            return vlm_samples
        
        # Create lookup by normalized name
        vlm_names = {self._normalize_name(s.name): s for s in vlm_samples}
        
        # Add text samples not in VLM results
        merged = list(vlm_samples)
        for sample in text_samples:
            norm_name = self._normalize_name(sample.name)
            if norm_name not in vlm_names:
                sample.index = len(merged)
                merged.append(sample)
        
        return merged
    
    def _normalize_name(self, name: str) -> str:
        """Normalize sample name for comparison."""
        return re.sub(r'\s+', '', name.lower())
    
    def _match_samples_to_electropherograms(
        self, 
        document: PDFDocument,
        samples: List[Sample]
    ) -> List[Sample]:
        """
        Match samples to their electropherogram positions on pages.
        
        Uses spatial analysis to find electropherograms and match them
        to samples based on:
        1. Nearby text labels
        2. Vertical ordering (if samples are ordered in a table)
        
        Args:
            document: PDFDocument object
            samples: List of samples to match
            
        Returns:
            Updated samples with electropherogram positions
        """
        # Find all electropherogram regions
        all_regions = []
        for page in document.pages:
            regions = self.pdf_processor.extract_figure_regions(page)
            for region in regions:
                region["page"] = page.page_number
                all_regions.append(region)
        
        if not all_regions or not samples:
            return samples
        
        # Try to match by nearby text
        sample_names = [s.name for s in samples]
        
        for region in all_regions:
            page = document.pages[region["page"] - 1]
            bbox = region["bbox"]
            
            # Look for sample names in text blocks near this region
            for block in page.text_blocks:
                if block["type"] != "text":
                    continue
                
                block_bbox = block["bbox"]
                
                # Check if text is above or to the left of the figure
                is_nearby = (
                    # Text is above the figure
                    (block_bbox[3] < bbox[1] and 
                     block_bbox[3] > bbox[1] - 100 and
                     abs(block_bbox[0] - bbox[0]) < 200)
                    or
                    # Text is to the left of the figure
                    (block_bbox[2] < bbox[0] and
                     block_bbox[2] > bbox[0] - 150 and
                     abs(block_bbox[1] - bbox[1]) < 50)
                )
                
                if is_nearby:
                    # Check if any sample name is in this text
                    for i, sample in enumerate(samples):
                        if sample.name.lower() in block["text"].lower():
                            samples[i].electropherogram_bbox = bbox
                            samples[i].electropherogram_page = region["page"]
                            break
        
        # For unmatched samples, try matching by vertical order
        unmatched_samples = [s for s in samples if s.electropherogram_bbox is None]
        unmatched_regions = [r for r in all_regions 
                           if not any(s.electropherogram_bbox == r["bbox"] for s in samples)]
        
        # Sort both by their order/position
        unmatched_samples.sort(key=lambda s: s.index)
        unmatched_regions.sort(key=lambda r: (r["page"], r["bbox"][1]))
        
        # Match by position
        for i, sample in enumerate(unmatched_samples):
            if i < len(unmatched_regions):
                region = unmatched_regions[i]
                sample.electropherogram_bbox = region["bbox"]
                sample.electropherogram_page = region["page"]
        
        return samples
    
    def _parse_vlm_response(self, response: str) -> Optional[Dict]:
        """
        Parse JSON from VLM response.
        
        Args:
            response: Raw VLM response string
            
        Returns:
            Parsed JSON dict or None
        """
        # Try to find JSON in the response
        try:
            # First try direct parsing
            return json.loads(response)
        except json.JSONDecodeError:
            pass
        
        # Try to extract JSON from markdown code blocks
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass
        
        # Try to find JSON object anywhere in response
        json_match = re.search(r'\{[^{}]*"samples"[^{}]*\}', response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass
        
        return None
    
    def extract_sample_names_with_vlm(
        self, 
        page: PageLayout
    ) -> List[Dict[str, Any]]:
        """
        Use VLM to extract sample names and their positions from a page.
        
        This method specifically asks the VLM to identify sample labels
        near electropherogram traces.
        
        Args:
            page: PageLayout object
            
        Returns:
            List of dicts with sample name and position info
        """
        prompt = """Look at this Bioanalyzer electropherogram page carefully.

For EACH electropherogram trace visible, identify:
1. The sample name/label (look above, to the left, or in a legend)
2. The approximate vertical position (top/middle/bottom or pixel coordinates)
3. Any concentration or size information shown

Return a JSON array:
[
    {
        "sample_name": "Sample Name Here",
        "position": "top",
        "y_coordinate_approx": 100,
        "concentration": "12.3 ng/μL",
        "notes": "any other relevant info"
    }
]

List traces in order from top to bottom. Return ONLY valid JSON."""
        
        result = self.pdf_processor.analyze_page_with_vlm(page, prompt)
        
        try:
            parsed = self._parse_vlm_response(result["raw_response"])
            if isinstance(parsed, list):
                return parsed
            elif isinstance(parsed, dict) and "samples" in parsed:
                return parsed["samples"]
        except Exception:
            pass
        
        return []
