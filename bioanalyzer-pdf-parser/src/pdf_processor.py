"""
PDF Processor Module

Handles PDF to image conversion and initial layout parsing using Qwen2-VL.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
import fitz  # pymupdf
from pdf2image import convert_from_path


@dataclass
class PageLayout:
    """Represents the parsed layout of a single PDF page."""
    page_number: int
    image: np.ndarray
    pil_image: Image.Image
    width: int
    height: int
    text_blocks: List[Dict[str, Any]] = field(default_factory=list)
    figure_regions: List[Dict[str, Any]] = field(default_factory=list)
    tables: List[Dict[str, Any]] = field(default_factory=list)


@dataclass 
class PDFDocument:
    """Represents a parsed PDF document."""
    path: str
    num_pages: int
    pages: List[PageLayout] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class PDFProcessor:
    """
    Processes Bioanalyzer PDF files and extracts layout information.
    
    Uses PyMuPDF for text extraction and pdf2image for high-quality
    image rendering of pages.
    """
    
    def __init__(self, dpi: int = 300, use_gpu: bool = True):
        """
        Initialize the PDF processor.
        
        Args:
            dpi: Resolution for PDF to image conversion
            use_gpu: Whether to use GPU for model inference
        """
        self.dpi = dpi
        self.use_gpu = use_gpu
        self._vlm_model = None
        self._vlm_processor = None
    
    def load_pdf(self, pdf_path: str) -> PDFDocument:
        """
        Load a PDF file and convert pages to images.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            PDFDocument with page images and basic metadata
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        
        # Open with PyMuPDF for metadata and text
        doc = fitz.open(str(pdf_path))
        metadata = dict(doc.metadata) if doc.metadata else {}
        num_pages = len(doc)
        
        # Convert to high-res images
        pil_images = convert_from_path(
            str(pdf_path),
            dpi=self.dpi,
            fmt='png'
        )
        
        pages = []
        for i, pil_img in enumerate(pil_images):
            # Extract text blocks from this page
            page = doc[i]
            text_blocks = self._extract_text_blocks(page)
            
            # Convert PIL to numpy
            np_img = np.array(pil_img)
            
            page_layout = PageLayout(
                page_number=i + 1,
                image=np_img,
                pil_image=pil_img,
                width=pil_img.width,
                height=pil_img.height,
                text_blocks=text_blocks
            )
            pages.append(page_layout)
        
        doc.close()
        
        return PDFDocument(
            path=str(pdf_path),
            num_pages=num_pages,
            pages=pages,
            metadata=metadata
        )
    
    def _extract_text_blocks(self, page: fitz.Page) -> List[Dict[str, Any]]:
        """
        Extract text blocks with bounding boxes from a PDF page.
        
        Args:
            page: PyMuPDF page object
            
        Returns:
            List of text blocks with text, bbox, and metadata
        """
        blocks = []
        text_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
        
        for block in text_dict.get("blocks", []):
            if block.get("type") == 0:  # Text block
                block_text = ""
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        block_text += span.get("text", "")
                    block_text += "\n"
                
                blocks.append({
                    "type": "text",
                    "text": block_text.strip(),
                    "bbox": block.get("bbox"),  # (x0, y0, x1, y1)
                    "block_no": block.get("number")
                })
            elif block.get("type") == 1:  # Image block
                blocks.append({
                    "type": "image",
                    "bbox": block.get("bbox"),
                    "block_no": block.get("number")
                })
        
        return blocks
    
    def _load_vlm_model(self):
        """Lazy-load the Qwen2-VL model."""
        if self._vlm_model is not None:
            return
        
        import torch
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        
        model_name = "Qwen/Qwen2-VL-7B-Instruct"
        
        print(f"Loading {model_name}...")
        
        # Determine device and dtype
        if self.use_gpu and torch.cuda.is_available():
            device_map = "auto"
            torch_dtype = torch.bfloat16
        else:
            device_map = "cpu"
            torch_dtype = torch.float32
        
        self._vlm_processor = AutoProcessor.from_pretrained(model_name)
        self._vlm_model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
            low_cpu_mem_usage=True
        )
        
        print("Model loaded successfully!")
    
    def analyze_page_with_vlm(
        self, 
        page: PageLayout, 
        prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyze a page using Qwen2-VL vision-language model.
        
        Args:
            page: PageLayout object with the page image
            prompt: Custom prompt for analysis (uses default if None)
            
        Returns:
            Dict with extracted information
        """
        self._load_vlm_model()
        
        if prompt is None:
            prompt = self._get_default_analysis_prompt()
        
        # Prepare the message for Qwen2-VL
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": page.pil_image},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        # Process with the model
        text = self._vlm_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        from qwen_vl_utils import process_vision_info
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = self._vlm_processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        )
        
        # Move to device
        device = next(self._vlm_model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate
        import torch
        with torch.no_grad():
            generated_ids = self._vlm_model.generate(
                **inputs,
                max_new_tokens=2048,
                do_sample=False
            )
        
        # Decode
        generated_ids_trimmed = [
            out_ids[len(in_ids):] 
            for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]
        
        response = self._vlm_processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]
        
        return {"raw_response": response, "page_number": page.page_number}
    
    def _get_default_analysis_prompt(self) -> str:
        """Get the default prompt for Bioanalyzer PDF analysis."""
        return """Analyze this Bioanalyzer electropherogram report page. Extract the following information in JSON format:

1. "sample_table": If there's a table with sample information, extract it as a list of objects with fields like:
   - sample_name
   - concentration
   - size
   - any other relevant columns

2. "electropherograms": For each electropherogram trace visible on this page, identify:
   - sample_name: The sample name associated with this trace
   - position: Approximate position on page (top/middle/bottom or coordinates)
   - x_axis_label: What the x-axis represents (usually "Size (bp)" or "Time")
   - y_axis_label: What the y-axis represents (usually "Fluorescence" or "FU")

3. "page_type": One of "summary_table", "electropherogram_page", "mixed", or "other"

Return ONLY valid JSON, no additional text."""
    
    def extract_figure_regions(
        self, 
        page: PageLayout,
        min_area_ratio: float = 0.05
    ) -> List[Dict[str, Any]]:
        """
        Detect figure/plot regions on a page using image analysis.
        
        This is a fallback method that doesn't require the VLM.
        Uses edge detection and contour analysis to find plot regions.
        
        Args:
            page: PageLayout object
            min_area_ratio: Minimum area as ratio of page size
            
        Returns:
            List of detected figure regions with bounding boxes
        """
        import cv2
        
        # Convert to grayscale
        gray = cv2.cvtColor(page.image, cv2.COLOR_RGB2GRAY)
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Dilate to connect nearby edges
        kernel = np.ones((5, 5), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=3)
        
        # Find contours
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Filter by area
        page_area = page.width * page.height
        min_area = page_area * min_area_ratio
        
        regions = []
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area >= min_area:
                x, y, w, h = cv2.boundingRect(contour)
                # Check aspect ratio - electropherograms are typically wide
                aspect_ratio = w / h if h > 0 else 0
                if aspect_ratio > 1.5:  # Wider than tall
                    regions.append({
                        "id": i,
                        "bbox": (x, y, x + w, y + h),
                        "area": area,
                        "aspect_ratio": aspect_ratio
                    })
        
        # Sort by y-coordinate (top to bottom)
        regions.sort(key=lambda r: r["bbox"][1])
        
        return regions
    
    def crop_region(
        self, 
        page: PageLayout, 
        bbox: Tuple[int, int, int, int],
        padding: int = 10
    ) -> np.ndarray:
        """
        Crop a region from the page image.
        
        Args:
            page: PageLayout object
            bbox: Bounding box (x0, y0, x1, y1)
            padding: Padding around the region
            
        Returns:
            Cropped image as numpy array
        """
        x0, y0, x1, y1 = bbox
        
        # Add padding with bounds checking
        x0 = max(0, x0 - padding)
        y0 = max(0, y0 - padding)
        x1 = min(page.width, x1 + padding)
        y1 = min(page.height, y1 + padding)
        
        return page.image[y0:y1, x0:x1].copy()
