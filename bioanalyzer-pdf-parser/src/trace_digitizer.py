"""
Trace Digitizer Module

Converts electropherogram trace images to numerical signal arrays.
Extracts the curve data (bp vs fluorescence) from rasterized plot images.
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from scipy import signal, interpolate
from scipy.ndimage import gaussian_filter1d
import cv2
from PIL import Image


@dataclass
class ElectropherogramSignal:
    """Represents a digitized electropherogram signal."""
    sample_name: str
    x_values: np.ndarray  # Base pairs (bp) or time
    y_values: np.ndarray  # Fluorescence intensity
    x_unit: str = "bp"
    y_unit: str = "FU"
    peaks: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "sample_name": self.sample_name,
            "x_values": self.x_values.tolist(),
            "y_values": self.y_values.tolist(),
            "x_unit": self.x_unit,
            "y_unit": self.y_unit,
            "peaks": self.peaks,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ElectropherogramSignal":
        """Create from dictionary."""
        return cls(
            sample_name=data["sample_name"],
            x_values=np.array(data["x_values"]),
            y_values=np.array(data["y_values"]),
            x_unit=data.get("x_unit", "bp"),
            y_unit=data.get("y_unit", "FU"),
            peaks=data.get("peaks", []),
            metadata=data.get("metadata", {})
        )


class TraceDigitizer:
    """
    Digitizes electropherogram traces from images.
    
    Converts rasterized plot images into numerical signal arrays by:
    1. Detecting the plot region and axes
    2. Extracting the trace curve using color/edge detection
    3. Converting pixel coordinates to data coordinates
    4. Identifying peaks
    """
    
    # Typical colors for Bioanalyzer traces (BGR format for OpenCV)
    TRACE_COLORS = {
        "blue": ([100, 0, 0], [255, 100, 100]),
        "green": ([0, 100, 0], [100, 255, 100]),
        "red": ([0, 0, 100], [100, 100, 255]),
        "black": ([0, 0, 0], [50, 50, 50]),
    }
    
    # Marker colors (lower/upper markers)
    MARKER_COLORS = {
        "purple": ([100, 0, 100], [200, 100, 200]),
        "green": ([0, 150, 0], [100, 255, 100]),
    }
    
    def __init__(
        self,
        default_x_range: Tuple[float, float] = (0, 10380),  # Default HS DNA range
        default_y_range: Tuple[float, float] = (0, 100),
        smoothing_sigma: float = 2.0
    ):
        """
        Initialize the trace digitizer.
        
        Args:
            default_x_range: Default x-axis range (bp) if not detected
            default_y_range: Default y-axis range (FU) if not detected
            smoothing_sigma: Gaussian smoothing sigma for noise reduction
        """
        self.default_x_range = default_x_range
        self.default_y_range = default_y_range
        self.smoothing_sigma = smoothing_sigma
    
    def digitize(
        self,
        image: np.ndarray,
        sample_name: str = "Unknown",
        x_range: Optional[Tuple[float, float]] = None,
        y_range: Optional[Tuple[float, float]] = None,
        detect_axes: bool = True
    ) -> ElectropherogramSignal:
        """
        Digitize an electropherogram trace from an image.
        
        Args:
            image: RGB image array containing the electropherogram
            sample_name: Name of the sample
            x_range: X-axis range (min, max) in bp
            y_range: Y-axis range (min, max) in FU
            detect_axes: Whether to attempt automatic axis detection
            
        Returns:
            ElectropherogramSignal with digitized data
        """
        # Use defaults if not provided
        x_range = x_range or self.default_x_range
        y_range = y_range or self.default_y_range
        
        # Detect plot region
        plot_region, plot_bbox = self._detect_plot_region(image)
        
        if plot_region is None:
            plot_region = image
            plot_bbox = (0, 0, image.shape[1], image.shape[0])
        
        # Try to detect axes from labels
        if detect_axes:
            detected_x, detected_y = self._detect_axis_ranges(image, plot_bbox)
            if detected_x:
                x_range = detected_x
            if detected_y:
                y_range = detected_y
        
        # Extract trace curve
        trace_points = self._extract_trace_curve(plot_region)
        
        if len(trace_points) < 2:
            # Fallback: try different extraction method
            trace_points = self._extract_trace_by_intensity(plot_region)
        
        if len(trace_points) < 2:
            raise ValueError("Could not extract trace curve from image")
        
        # Convert pixel coordinates to data coordinates
        x_values, y_values = self._convert_to_data_coords(
            trace_points, plot_region.shape, x_range, y_range
        )
        
        # Smooth the signal
        if self.smoothing_sigma > 0:
            y_values = gaussian_filter1d(y_values, self.smoothing_sigma)
        
        # Detect peaks
        peaks = self._detect_peaks(x_values, y_values)
        
        return ElectropherogramSignal(
            sample_name=sample_name,
            x_values=x_values,
            y_values=y_values,
            x_unit="bp",
            y_unit="FU",
            peaks=peaks,
            metadata={
                "x_range": x_range,
                "y_range": y_range,
                "num_raw_points": len(trace_points),
                "plot_bbox": plot_bbox
            }
        )
    
    def _detect_plot_region(
        self, 
        image: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
        """
        Detect the main plot region in the image.
        
        Looks for a rectangular region bounded by axes lines.
        
        Args:
            image: RGB image array
            
        Returns:
            Tuple of (cropped plot region, bounding box) or (None, None)
        """
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Detect lines using Hough transform
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi/180, 100,
            minLineLength=50, maxLineGap=10
        )
        
        if lines is None:
            return None, None
        
        # Find horizontal and vertical lines
        h_lines = []
        v_lines = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            
            if angle < 10 or angle > 170:  # Horizontal
                h_lines.append((min(y1, y2), max(y1, y2), min(x1, x2), max(x1, x2)))
            elif 80 < angle < 100:  # Vertical
                v_lines.append((min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)))
        
        if not h_lines or not v_lines:
            return None, None
        
        # Find the plot bounds
        # Bottom axis line: lowest horizontal line
        h_lines.sort(key=lambda x: x[0], reverse=True)
        bottom_y = h_lines[0][0]
        
        # Left axis line: leftmost vertical line
        v_lines.sort(key=lambda x: x[0])
        left_x = v_lines[0][0]
        
        # Find top and right bounds
        top_y = 0
        for h in h_lines:
            if h[0] < bottom_y - 50:  # At least 50 pixels above bottom
                top_y = max(top_y, h[0])
        
        if top_y == 0:
            top_y = int(bottom_y * 0.1)  # Default to 10% from top
        
        right_x = image.shape[1]
        for v in v_lines:
            if v[0] > left_x + 50:
                right_x = min(right_x, v[0])
        
        # Add some margin
        margin = 5
        top_y = max(0, top_y - margin)
        left_x = max(0, left_x + margin)
        bottom_y = min(image.shape[0], bottom_y - margin)
        right_x = min(image.shape[1], right_x + margin)
        
        bbox = (left_x, top_y, right_x, bottom_y)
        cropped = image[top_y:bottom_y, left_x:right_x]
        
        return cropped, bbox
    
    def _detect_axis_ranges(
        self, 
        image: np.ndarray,
        plot_bbox: Tuple[int, int, int, int]
    ) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
        """
        Attempt to detect axis ranges from axis labels.
        
        Uses OCR or pattern matching to find axis tick labels.
        
        Args:
            image: Full image
            plot_bbox: Bounding box of plot region
            
        Returns:
            Tuple of (x_range, y_range) or (None, None)
        """
        # This would ideally use OCR (pytesseract) to read axis labels
        # For now, we return None to use defaults
        # TODO: Implement OCR-based axis detection
        return None, None
    
    def _extract_trace_curve(
        self, 
        plot_image: np.ndarray
    ) -> np.ndarray:
        """
        Extract trace curve points using color detection.
        
        Args:
            plot_image: Cropped plot region image
            
        Returns:
            Array of (x, y) points along the trace
        """
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(plot_image, cv2.COLOR_RGB2HSV)
        
        # Try to find blue trace (most common)
        # Blue in HSV: H=100-130, S=50-255, V=50-255
        lower_blue = np.array([100, 50, 50])
        upper_blue = np.array([130, 255, 255])
        mask = cv2.inRange(hsv, lower_blue, upper_blue)
        
        # If blue trace not found, try black
        if cv2.countNonZero(mask) < 100:
            gray = cv2.cvtColor(plot_image, cv2.COLOR_RGB2GRAY)
            # Dark pixels that aren't part of grid
            mask = cv2.inRange(gray, 0, 80)
        
        # Clean up mask
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        
        if not contours:
            return np.array([])
        
        # Find the longest contour (likely the main trace)
        longest = max(contours, key=lambda c: cv2.arcLength(c, False))
        points = longest.squeeze()
        
        if points.ndim == 1:
            return np.array([])
        
        # Sort by x coordinate
        points = points[points[:, 0].argsort()]
        
        return points
    
    def _extract_trace_by_intensity(
        self, 
        plot_image: np.ndarray
    ) -> np.ndarray:
        """
        Extract trace by finding the darkest/most contrasting pixels per column.
        
        Fallback method when color detection fails.
        
        Args:
            plot_image: Cropped plot region image
            
        Returns:
            Array of (x, y) points along the trace
        """
        gray = cv2.cvtColor(plot_image, cv2.COLOR_RGB2GRAY)
        
        # Invert so dark lines become bright
        inverted = 255 - gray
        
        # Apply threshold to find potential trace pixels
        _, binary = cv2.threshold(inverted, 150, 255, cv2.THRESH_BINARY)
        
        points = []
        height, width = gray.shape
        
        for x in range(width):
            column = binary[:, x]
            trace_pixels = np.where(column > 0)[0]
            
            if len(trace_pixels) > 0:
                # Take the pixel with highest value in original inverted image
                col_intensities = inverted[:, x]
                y = np.argmax(col_intensities * (column > 0))
                if col_intensities[y] > 100:  # Threshold for valid trace
                    points.append([x, y])
        
        return np.array(points) if points else np.array([])
    
    def _convert_to_data_coords(
        self,
        pixel_points: np.ndarray,
        image_shape: Tuple[int, int, int],
        x_range: Tuple[float, float],
        y_range: Tuple[float, float]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert pixel coordinates to data coordinates.
        
        Args:
            pixel_points: Array of (x, y) pixel coordinates
            image_shape: Shape of the plot image (height, width, channels)
            x_range: X-axis data range (min, max)
            y_range: Y-axis data range (min, max)
            
        Returns:
            Tuple of (x_values, y_values) in data coordinates
        """
        height, width = image_shape[:2]
        x_min, x_max = x_range
        y_min, y_max = y_range
        
        # Pixel x -> data x (left to right)
        x_data = x_min + (pixel_points[:, 0] / width) * (x_max - x_min)
        
        # Pixel y -> data y (top to bottom in image, but bottom to top in plot)
        y_data = y_max - (pixel_points[:, 1] / height) * (y_max - y_min)
        
        # Interpolate to regular x grid for easier analysis
        x_regular = np.linspace(x_min, x_max, 1000)
        
        # Handle potential duplicates in x_data
        unique_indices = np.unique(x_data, return_index=True)[1]
        x_unique = x_data[unique_indices]
        y_unique = y_data[unique_indices]
        
        # Sort by x
        sort_idx = np.argsort(x_unique)
        x_unique = x_unique[sort_idx]
        y_unique = y_unique[sort_idx]
        
        if len(x_unique) < 2:
            return x_data, y_data
        
        # Interpolate
        f = interpolate.interp1d(
            x_unique, y_unique, 
            kind='linear', 
            fill_value='extrapolate',
            bounds_error=False
        )
        y_regular = f(x_regular)
        
        # Clip to valid range
        y_regular = np.clip(y_regular, y_min, y_max)
        
        return x_regular, y_regular
    
    def _detect_peaks(
        self,
        x_values: np.ndarray,
        y_values: np.ndarray,
        prominence: float = 5.0,
        min_width: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Detect peaks in the electropherogram signal.
        
        Args:
            x_values: X coordinates (bp)
            y_values: Y coordinates (fluorescence)
            prominence: Minimum peak prominence
            min_width: Minimum peak width in samples
            
        Returns:
            List of peak dictionaries with position, height, width
        """
        # Find peaks
        peak_indices, properties = signal.find_peaks(
            y_values,
            prominence=prominence,
            width=min_width,
            rel_height=0.5
        )
        
        peaks = []
        for i, idx in enumerate(peak_indices):
            peak_info = {
                "position_bp": float(x_values[idx]),
                "height_fu": float(y_values[idx]),
                "prominence": float(properties["prominences"][i]),
                "width_bp": float(
                    (properties["widths"][i] / len(x_values)) * 
                    (x_values[-1] - x_values[0])
                ),
                "left_base_bp": float(x_values[int(properties["left_bases"][i])]),
                "right_base_bp": float(x_values[int(properties["right_bases"][i])]),
            }
            peaks.append(peak_info)
        
        # Sort by position
        peaks.sort(key=lambda p: p["position_bp"])
        
        return peaks
    
    def identify_markers(
        self,
        electropherogram: ElectropherogramSignal,
        lower_marker_bp: float = 35,
        upper_marker_bp: float = 10380,
        tolerance_bp: float = 50
    ) -> Dict[str, Optional[Dict[str, Any]]]:
        """
        Identify lower and upper marker peaks.
        
        Args:
            electropherogram: ElectropherogramSignal object
            lower_marker_bp: Expected position of lower marker
            upper_marker_bp: Expected position of upper marker
            tolerance_bp: Tolerance for marker position matching
            
        Returns:
            Dict with "lower_marker" and "upper_marker" peak info
        """
        markers = {"lower_marker": None, "upper_marker": None}
        
        for peak in electropherogram.peaks:
            pos = peak["position_bp"]
            
            if abs(pos - lower_marker_bp) < tolerance_bp:
                if markers["lower_marker"] is None or \
                   abs(pos - lower_marker_bp) < abs(markers["lower_marker"]["position_bp"] - lower_marker_bp):
                    markers["lower_marker"] = peak
            
            if abs(pos - upper_marker_bp) < tolerance_bp:
                if markers["upper_marker"] is None or \
                   abs(pos - upper_marker_bp) < abs(markers["upper_marker"]["position_bp"] - upper_marker_bp):
                    markers["upper_marker"] = peak
        
        return markers
    
    def normalize_signal(
        self,
        electropherogram: ElectropherogramSignal,
        method: str = "minmax"
    ) -> ElectropherogramSignal:
        """
        Normalize the signal values.
        
        Args:
            electropherogram: Input signal
            method: Normalization method ("minmax", "zscore", "marker")
            
        Returns:
            New ElectropherogramSignal with normalized values
        """
        y = electropherogram.y_values.copy()
        
        if method == "minmax":
            y_min, y_max = y.min(), y.max()
            if y_max > y_min:
                y = (y - y_min) / (y_max - y_min)
        
        elif method == "zscore":
            y = (y - y.mean()) / y.std()
        
        elif method == "marker":
            # Normalize using lower marker peak
            markers = self.identify_markers(electropherogram)
            if markers["lower_marker"]:
                marker_height = markers["lower_marker"]["height_fu"]
                y = y / marker_height
        
        return ElectropherogramSignal(
            sample_name=electropherogram.sample_name,
            x_values=electropherogram.x_values.copy(),
            y_values=y,
            x_unit=electropherogram.x_unit,
            y_unit=f"normalized_{electropherogram.y_unit}",
            peaks=electropherogram.peaks,
            metadata={
                **electropherogram.metadata,
                "normalization": method
            }
        )
