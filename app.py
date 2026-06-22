"""
Video Compression Fidelity Analyzer

Purpose:
Compare a selected segment from a source video against the same time segment in an encoded video.
The application estimates compression efficiency using file-size reduction and approximates visual
fidelity loss with frame-level MSE, PSNR, and SSIM metrics.

Run GUI:
    python app.py

Run CLI:
    python app.py --source original.mp4 --encoded encoded.mp4 --start 00:01:15 --duration 15 --samples 30
"""

from __future__ import annotations

import argparse
import math
import os
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from skimage.metrics import structural_similarity as structural_similarity
except ImportError:  # handled cleanly at runtime
    structural_similarity = None

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except ImportError:  # allows CLI use on systems without Tkinter
    tk = None
    filedialog = None
    messagebox = None
    ttk = None


@dataclass
class VideoInfo:
    path: str
    name: str
    size_bytes: int
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float
    bitrate_mbps: float


@dataclass
class FrameMetrics:
    timestamp: float
    mse: float
    psnr: float
    ssim: Optional[float]


def parse_time_to_seconds(value: str | float | int) -> float:
    """Accepts seconds, MM:SS, or HH:MM:SS and returns seconds as a float."""
    if isinstance(value, (int, float)):
        if value < 0:
            raise ValueError("Time cannot be negative.")
        return float(value)

    text = str(value).strip()
    if not text:
        raise ValueError("Time value cannot be empty.")

    # Plain seconds, including decimals.
    try:
        seconds = float(text)
        if seconds < 0:
            raise ValueError("Time cannot be negative.")
        return seconds
    except ValueError:
        pass

    parts = text.split(":")
    if len(parts) not in (2, 3):
        raise ValueError("Use seconds, MM:SS, or HH:MM:SS.")

    try:
        numeric_parts = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError("Time contains invalid characters.") from exc

    if any(part < 0 for part in numeric_parts):
        raise ValueError("Time cannot be negative.")

    if len(parts) == 2:
        minutes, seconds = numeric_parts
        return minutes * 60 + seconds

    hours, minutes, seconds = numeric_parts
    return hours * 3600 + minutes * 60 + seconds


def bytes_to_mb(size_bytes: int) -> float:
    return size_bytes / (1024 * 1024)


def seconds_to_hms(seconds: float) -> str:
    total = int(round(seconds))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def get_video_info(path: str) -> VideoInfo:
    if not path:
        raise ValueError("Video path was not provided.")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Video file not found: {path}")

    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise ValueError(f"Could not open video file: {path}")

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        capture.release()

    if fps <= 0 or frame_count <= 0:
        duration = 0.0
    else:
        duration = frame_count / fps

    size_bytes = os.path.getsize(path)
    bitrate_mbps = (size_bytes * 8 / duration / 1_000_000) if duration > 0 else 0.0

    return VideoInfo(
        path=path,
        name=os.path.basename(path),
        size_bytes=size_bytes,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_seconds=duration,
        bitrate_mbps=bitrate_mbps,
    )


def read_frame_at_timestamp(capture: cv2.VideoCapture, timestamp: float) -> Optional[np.ndarray]:
    """Reads the frame nearest to timestamp and returns RGB uint8 image data."""
    capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp) * 1000.0)
    success, frame_bgr = capture.read()
    if not success or frame_bgr is None:
        return None
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def calculate_mse(source_frame: np.ndarray, encoded_frame: np.ndarray) -> float:
    difference = source_frame.astype(np.float64) - encoded_frame.astype(np.float64)
    return float(np.mean(np.square(difference)))


def calculate_psnr(mse: float) -> float:
    if mse <= 0:
        return float("inf")
    return float(20 * math.log10(255.0 / math.sqrt(mse)))


def calculate_ssim(source_frame: np.ndarray, encoded_frame: np.ndarray) -> Optional[float]:
    if structural_similarity is None:
        return None

    # For very small frames, SSIM's default window can be too large.
    min_dimension = min(source_frame.shape[0], source_frame.shape[1])
    if min_dimension < 7:
        return None

    try:
        return float(
            structural_similarity(
                source_frame,
                encoded_frame,
                channel_axis=2,
                data_range=255,
            )
        )
    except TypeError:
        # Older scikit-image versions used multichannel=True.
        return float(
            structural_similarity(
                source_frame,
                encoded_frame,
                multichannel=True,
                data_range=255,
            )
        )


def compare_frames(source_frame: np.ndarray, encoded_frame: np.ndarray, timestamp: float) -> FrameMetrics:
    """Compares two frames. Encoded frame is resized if the encoded video resolution differs."""
    if source_frame.shape != encoded_frame.shape:
        encoded_frame = cv2.resize(
            encoded_frame,
            (source_frame.shape[1], source_frame.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    mse = calculate_mse(source_frame, encoded_frame)
    psnr = calculate_psnr(mse)
    ssim = calculate_ssim(source_frame, encoded_frame)
    return FrameMetrics(timestamp=timestamp, mse=mse, psnr=psnr, ssim=ssim)


def build_sample_timestamps(start_seconds: float, duration_seconds: float, sample_count: int) -> List[float]:
    if duration_seconds <= 0:
        raise ValueError("Segment duration must be greater than zero.")
    if sample_count <= 0:
        raise ValueError("Sample count must be greater than zero.")

    if sample_count == 1:
        return [start_seconds + duration_seconds / 2]

    # Avoid sampling exactly on the segment boundary because some containers seek imprecisely.
    padding = min(0.25, duration_seconds / 10)
    left = start_seconds + padding
    right = start_seconds + duration_seconds - padding
    if right <= left:
        left = start_seconds
        right = start_seconds + duration_seconds
    return [float(x) for x in np.linspace(left, right, sample_count)]


def interpret_fidelity(avg_psnr: float, avg_ssim: Optional[float]) -> str:
    """Provides a practical human-readable quality band."""
    if avg_ssim is not None:
        if avg_ssim >= 0.985:
            return "Near-lossless or visually negligible loss for most footage."
        if avg_ssim >= 0.955:
            return "Light visual loss; usually acceptable for delivery/export testing."
        if avg_ssim >= 0.900:
            return "Moderate visual loss; compression artifacts may be noticeable."
        return "Heavy visual loss; visible degradation is likely."

    if avg_psnr == float("inf") or avg_psnr >= 45:
        return "Near-lossless by PSNR; SSIM was unavailable."
    if avg_psnr >= 35:
        return "Light visual loss by PSNR; SSIM was unavailable."
    if avg_psnr >= 28:
        return "Moderate visual loss by PSNR; SSIM was unavailable."
    return "Heavy visual loss by PSNR; SSIM was unavailable."


def analyze_videos(
    source_path: str,
    encoded_path: str,
    start_time: str | float,
    segment_duration: str | float,
    sample_count: int = 30,
) -> Dict[str, object]:
    """Main analysis function used by both GUI and CLI."""
    source_info = get_video_info(source_path)
    encoded_info = get_video_info(encoded_path)

    start_seconds = parse_time_to_seconds(start_time)
    duration_seconds = parse_time_to_seconds(segment_duration)
    sample_count = int(sample_count)

    if source_info.duration_seconds <= 0:
        raise ValueError("Could not determine source video duration.")
    if encoded_info.duration_seconds <= 0:
        raise ValueError("Could not determine encoded video duration.")

    shortest_duration = min(source_info.duration_seconds, encoded_info.duration_seconds)
    if start_seconds >= shortest_duration:
        raise ValueError("Segment start time is beyond the end of one of the videos.")
    if start_seconds + duration_seconds > shortest_duration:
        raise ValueError(
            "Selected segment extends beyond one of the videos. Choose an earlier start time or shorter duration."
        )

    source_capture = cv2.VideoCapture(source_path)
    encoded_capture = cv2.VideoCapture(encoded_path)
    if not source_capture.isOpened() or not encoded_capture.isOpened():
        raise ValueError("Could not open one or both videos for frame comparison.")

    metrics: List[FrameMetrics] = []
    skipped_timestamps: List[float] = []

    try:
        timestamps = build_sample_timestamps(start_seconds, duration_seconds, sample_count)
        for timestamp in timestamps:
            source_frame = read_frame_at_timestamp(source_capture, timestamp)
            encoded_frame = read_frame_at_timestamp(encoded_capture, timestamp)
            if source_frame is None or encoded_frame is None:
                skipped_timestamps.append(timestamp)
                continue
            metrics.append(compare_frames(source_frame, encoded_frame, timestamp))
    finally:
        source_capture.release()
        encoded_capture.release()

    if not metrics:
        raise ValueError("No frames could be compared. Try a different segment or video format.")

    avg_mse = float(np.mean([item.mse for item in metrics]))
    psnr_values = [item.psnr for item in metrics if not math.isinf(item.psnr)]
    avg_psnr = float(np.mean(psnr_values)) if psnr_values else float("inf")

    ssim_values = [item.ssim for item in metrics if item.ssim is not None]
    avg_ssim = float(np.mean(ssim_values)) if ssim_values else None

    source_size_mb = bytes_to_mb(source_info.size_bytes)
    encoded_size_mb = bytes_to_mb(encoded_info.size_bytes)
    size_difference_mb = source_size_mb - encoded_size_mb
    size_reduction_percent = ((source_info.size_bytes - encoded_info.size_bytes) / source_info.size_bytes) * 100
    encoded_percent_of_source = (encoded_info.size_bytes / source_info.size_bytes) * 100
    compression_ratio = source_info.size_bytes / encoded_info.size_bytes if encoded_info.size_bytes > 0 else float("inf")

    source_segment_mb = source_size_mb * (duration_seconds / source_info.duration_seconds)
    encoded_segment_mb = encoded_size_mb * (duration_seconds / encoded_info.duration_seconds)

    if avg_ssim is not None:
        estimated_fidelity_loss_percent = max(0.0, min(100.0, (1.0 - avg_ssim) * 100.0))
    else:
        # PSNR fallback: not a true perceptual percentage, but useful when SSIM is unavailable.
        estimated_fidelity_loss_percent = max(0.0, min(100.0, (45.0 - avg_psnr) / 45.0 * 100.0))

    warnings: List[str] = []
    duration_delta = abs(source_info.duration_seconds - encoded_info.duration_seconds)
    if duration_delta > 0.5:
        warnings.append(
            f"Video durations differ by about {duration_delta:.2f} seconds. Results assume matching timestamps."
        )
    if (source_info.width, source_info.height) != (encoded_info.width, encoded_info.height):
        warnings.append(
            "Encoded frames were resized to the source resolution before comparison because the resolutions differ."
        )
    if structural_similarity is None:
        warnings.append("scikit-image is not installed, so SSIM was unavailable. Install requirements.txt for full fidelity metrics.")
    if skipped_timestamps:
        warnings.append(f"Skipped {len(skipped_timestamps)} timestamp(s) because a frame could not be read.")
    if size_reduction_percent < 0:
        warnings.append("Encoded file is larger than the source file, so compression reduction is negative.")

    return {
        "source_info": source_info,
        "encoded_info": encoded_info,
        "segment_start_seconds": start_seconds,
        "segment_duration_seconds": duration_seconds,
        "samples_requested": sample_count,
        "samples_compared": len(metrics),
        "avg_mse": avg_mse,
        "avg_psnr": avg_psnr,
        "avg_ssim": avg_ssim,
        "estimated_fidelity_loss_percent": estimated_fidelity_loss_percent,
        "source_size_mb": source_size_mb,
        "encoded_size_mb": encoded_size_mb,
        "size_difference_mb": size_difference_mb,
        "size_reduction_percent": size_reduction_percent,
        "encoded_percent_of_source": encoded_percent_of_source,
        "compression_ratio": compression_ratio,
        "source_segment_mb": source_segment_mb,
        "encoded_segment_mb": encoded_segment_mb,
        "warnings": warnings,
        "interpretation": interpret_fidelity(avg_psnr, avg_ssim),
        "frame_metrics": metrics,
    }


def format_float(value: Optional[float], digits: int = 2) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float) and math.isinf(value):
        return "Infinity"
    return f"{value:.{digits}f}"


def format_analysis_report(result: Dict[str, object]) -> str:
    source_info: VideoInfo = result["source_info"]  # type: ignore[assignment]
    encoded_info: VideoInfo = result["encoded_info"]  # type: ignore[assignment]
    source_display_name = source_info.name.replace("_", " ")
    encoded_display_name = encoded_info.name.replace("_", " ")
    warnings: List[str] = result["warnings"]  # type: ignore[assignment]

    lines = [
        "VIDEO COMPRESSION FIDELITY ANALYSIS",
        "=" * 42,
        "",
        "INPUT FILES",
        f"Source video:  {source_display_name}",
        f"Encoded video: {encoded_display_name}",
        "",
        "SEGMENT ANALYZED",
        f"Start time: {seconds_to_hms(float(result['segment_start_seconds']))} ({float(result['segment_start_seconds']):.2f} sec)",
        f"Duration:   {float(result['segment_duration_seconds']):.2f} sec",
        f"Frames sampled: {result['samples_compared']} of {result['samples_requested']} requested",
        "",
        "VIDEO PROPERTIES",
        f"Source:  {source_info.width}x{source_info.height}, {source_info.fps:.2f} fps, {seconds_to_hms(source_info.duration_seconds)}, {source_info.bitrate_mbps:.2f} Mbps estimated bitrate",
        f"Encoded: {encoded_info.width}x{encoded_info.height}, {encoded_info.fps:.2f} fps, {seconds_to_hms(encoded_info.duration_seconds)}, {encoded_info.bitrate_mbps:.2f} Mbps estimated bitrate",
        "",
        "COMPRESSION ESTIMATE",
        f"Source file size:  {format_float(float(result['source_size_mb']))} MB",
        f"Encoded file size: {format_float(float(result['encoded_size_mb']))} MB",
        f"Size difference:   {format_float(float(result['size_difference_mb']))} MB",
        f"Size reduction:    {format_float(float(result['size_reduction_percent']))}%",
        f"Encoded size is:   {format_float(float(result['encoded_percent_of_source']))}% of source",
        f"Compression ratio: {format_float(float(result['compression_ratio']))}:1",
        "",
        "APPROXIMATE SEGMENT SIZE ESTIMATE",
        f"Source segment:  {format_float(float(result['source_segment_mb']))} MB",
        f"Encoded segment: {format_float(float(result['encoded_segment_mb']))} MB",
        "",
        "VISUAL FIDELITY ESTIMATE",
        f"Average MSE:  {format_float(float(result['avg_mse']), 4)}",
        f"Average PSNR: {format_float(float(result['avg_psnr']))} dB",
        f"Average SSIM: {format_float(result['avg_ssim'], 4)}",
        f"Estimated visual fidelity loss: {format_float(float(result['estimated_fidelity_loss_percent']))}%",
        f"Interpretation: {result['interpretation']}",
    ]

    if warnings:
        lines.extend(["", "WARNINGS / NOTES"])
        for warning in warnings:
            lines.append(f"- {warning}")

    lines.extend(
        [
            "",
            "METRIC NOTES",
            "- Compression estimate is based on file-size reduction because both videos are expected to have the same duration.",
            "- MSE measures pixel error. Lower is better.",
            "- PSNR estimates signal quality in decibels. Higher is better.",
            "- SSIM estimates structural similarity from 0 to 1. Higher is better.",
            "- The fidelity-loss percentage is an approximation derived primarily from SSIM, not an absolute human-vision score.",
        ]
    )
    return "\n".join(lines)


class CompressionAnalyzerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Video Compression Fidelity Analyzer")
        self.root.geometry("1080x720")
        self.root.minsize(900, 600)

        self.source_path = ""
        self.encoded_path = ""
        self.source_display = tk.StringVar()
        self.encoded_display = tk.StringVar()
        self.start_time = tk.StringVar(value="0")
        self.segment_duration = tk.StringVar(value="15")
        self.sample_count = tk.StringVar(value="30")
        self.status_text = tk.StringVar(value="Select a source video, encoded video, segment start, and duration.")

        self._build_ui()

    def _configure_theme(self) -> None:
        self.colors = {
            "sidebar": "#2b2a33",
            "workspace": "#1f1e25",
            "grid": "#302f38",
            "text": "#f3f1ec",
            "muted": "#a7a3ae",
            "border": "#34333c",
            "card": "#2b2a33",
            "hover": "#36343e",
            "selected": "#41404a",
            "primary": "#16151b",
        }

        self.root.configure(background=self.colors["workspace"])
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure(".", font=("Segoe UI", 9), background=self.colors["card"], foreground=self.colors["text"])
        style.configure("App.TFrame", background=self.colors["workspace"])
        style.configure("Sidebar.TFrame", background=self.colors["sidebar"])
        style.configure("Card.TFrame", background=self.colors["card"])
        style.configure("TLabel", background=self.colors["card"], foreground=self.colors["text"])
        style.configure("Sidebar.TLabel", background=self.colors["sidebar"], foreground=self.colors["text"])
        style.configure("Muted.TLabel", background=self.colors["card"], foreground=self.colors["muted"])
        style.configure(
            "SidebarSection.TLabel",
            background=self.colors["sidebar"],
            foreground=self.colors["muted"],
            font=("Segoe UI Semibold", 8),
        )
        style.configure("Title.TLabel", background=self.colors["card"], foreground=self.colors["text"], font=("Segoe UI Semibold", 13))
        style.configure("CardTitle.TLabel", background=self.colors["card"], foreground=self.colors["text"], font=("Segoe UI Semibold", 11))
        style.configure("Status.TLabel", background=self.colors["workspace"], foreground=self.colors["muted"])

        style.configure(
            "TEntry",
            fieldbackground=self.colors["primary"],
            background=self.colors["primary"],
            foreground=self.colors["text"],
            bordercolor=self.colors["border"],
            lightcolor=self.colors["border"],
            darkcolor=self.colors["border"],
            insertcolor=self.colors["text"],
            padding=(8, 4),
            relief="flat",
        )
        style.map(
            "TEntry",
            fieldbackground=[("readonly", self.colors["primary"]), ("disabled", self.colors["hover"])],
            foreground=[("readonly", self.colors["text"]), ("disabled", self.colors["muted"])],
        )

        style.configure(
            "TButton",
            background=self.colors["card"],
            foreground=self.colors["text"],
            bordercolor=self.colors["border"],
            lightcolor=self.colors["border"],
            darkcolor=self.colors["border"],
            padding=(10, 4),
            relief="flat",
        )
        style.map(
            "TButton",
            background=[("active", self.colors["hover"]), ("disabled", self.colors["hover"])],
            foreground=[("disabled", self.colors["muted"])],
        )
        style.configure(
            "Primary.TButton",
            background=self.colors["primary"],
            foreground=self.colors["text"],
            bordercolor=self.colors["primary"],
            lightcolor=self.colors["primary"],
            darkcolor=self.colors["primary"],
            padding=(12, 5),
        )
        style.map("Primary.TButton", background=[("active", self.colors["selected"]), ("disabled", self.colors["hover"])])

        style.configure(
            "Vertical.TScrollbar",
            background=self.colors["card"],
            troughcolor=self.colors["workspace"],
            bordercolor=self.colors["border"],
            arrowcolor=self.colors["muted"],
            lightcolor=self.colors["border"],
            darkcolor=self.colors["border"],
            relief="flat",
        )

    def _build_ui(self) -> None:
        self._configure_theme()

        shell = ttk.Frame(self.root, style="App.TFrame")
        shell.pack(fill=tk.BOTH, expand=True)

        sidebar = ttk.Frame(shell, width=322, style="Sidebar.TFrame")
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)

        workspace = tk.Canvas(shell, background=self.colors["workspace"], highlightthickness=0, borderwidth=0)
        workspace.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        workspace.bind("<Configure>", self._draw_workspace_grid)

        ttk.Label(sidebar, text="VIDEO FIDELITY", style="Sidebar.TLabel", font=("Segoe UI Semibold", 13)).pack(
            anchor=tk.W, padx=18, pady=(18, 2)
        )
        ttk.Label(
            sidebar,
            text="COMPRESSION ANALYZER",
            style="SidebarSection.TLabel",
        ).pack(anchor=tk.W, padx=18, pady=(0, 20))

        ttk.Label(sidebar, text="INPUT FILES", style="SidebarSection.TLabel").pack(anchor=tk.W, padx=18, pady=(0, 7))
        file_frame = self._create_card(sidebar, padding=10)
        file_frame.pack(fill=tk.X, padx=14, pady=(0, 14))
        self._add_file_row(file_frame, "SOURCE VIDEO", self.source_display, self._choose_source, 0)
        self._add_file_row(file_frame, "ENCODED VIDEO", self.encoded_display, self._choose_encoded, 1)

        ttk.Label(sidebar, text="SEGMENT", style="SidebarSection.TLabel").pack(anchor=tk.W, padx=18, pady=(0, 7))
        settings_frame = self._create_card(sidebar, padding=10)
        settings_frame.pack(fill=tk.X, padx=14, pady=(0, 14))
        self._add_setting_row(settings_frame, "START TIME", self.start_time, "Seconds, MM:SS, or HH:MM:SS", 0)
        self._add_setting_row(settings_frame, "DURATION", self.segment_duration, "Seconds", 1)
        self._add_setting_row(settings_frame, "FRAME SAMPLES", self.sample_count, "30 default", 2)

        action_frame = ttk.Frame(sidebar, style="Sidebar.TFrame")
        action_frame.pack(fill=tk.X, padx=14, pady=(0, 14))
        self.analyze_button = ttk.Button(
            action_frame,
            text="Analyze Segment",
            command=self._start_analysis,
            style="Primary.TButton",
        )
        self.analyze_button.pack(fill=tk.X)

        secondary_frame = ttk.Frame(action_frame, style="Sidebar.TFrame")
        secondary_frame.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(secondary_frame, text="Save Report", command=self._save_report).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(secondary_frame, text="Clear", command=self._clear_report).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 0))

        ttk.Label(sidebar, textvariable=self.status_text, style="Sidebar.TLabel", wraplength=282).pack(
            side=tk.BOTTOM, anchor=tk.W, padx=18, pady=18
        )

        header_card = self._create_card(workspace, padding=14)
        ttk.Label(header_card, text="Analysis Workspace", style="Title.TLabel").pack(anchor=tk.W)
        ttk.Label(
            header_card,
            text="Compare a selected source-video segment against the same segment in an encoded export.",
            style="Muted.TLabel",
        ).pack(anchor=tk.W, pady=(3, 0))

        report_card = self._create_card(workspace, padding=10)
        ttk.Label(report_card, text="ANALYSIS REPORT", style="SidebarSection.TLabel").pack(anchor=tk.W, pady=(0, 8))

        text_frame = ttk.Frame(report_card, style="Card.TFrame")
        text_frame.pack(fill=tk.BOTH, expand=True)

        self.report_text = tk.Text(
            text_frame,
            wrap=tk.WORD,
            font=("Consolas", 9),
            undo=False,
            background=self.colors["primary"],
            foreground=self.colors["text"],
            insertbackground=self.colors["text"],
            selectbackground=self.colors["selected"],
            selectforeground=self.colors["text"],
            relief=tk.FLAT,
            borderwidth=0,
            padx=10,
            pady=8,
        )
        self.report_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scrollbar = ttk.Scrollbar(text_frame, command=self.report_text.yview, style="Vertical.TScrollbar")
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.report_text.configure(yscrollcommand=scrollbar.set)

        self.workspace_canvas = workspace
        self.header_window = workspace.create_window(18, 18, anchor=tk.NW, window=header_card)
        self.report_window = workspace.create_window(18, 116, anchor=tk.NW, window=report_card)
        workspace.bind("<Configure>", self._resize_workspace_cards, add="+")

    def _create_card(self, parent: tk.Widget, padding: int = 12) -> ttk.Frame:
        return tk.Frame(
            parent,
            background=self.colors["card"],
            highlightbackground=self.colors["border"],
            highlightcolor=self.colors["border"],
            highlightthickness=1,
            borderwidth=0,
            padx=padding,
            pady=padding,
        )

    def _draw_workspace_grid(self, event: tk.Event) -> None:
        canvas = event.widget
        canvas.delete("grid")
        spacing = 18
        for x in range(0, event.width, spacing):
            for y in range(0, event.height, spacing):
                canvas.create_oval(x, y, x + 1, y + 1, outline=self.colors["grid"], fill=self.colors["grid"], tags="grid")
        canvas.tag_lower("grid")

    def _resize_workspace_cards(self, event: tk.Event) -> None:
        width = max(320, event.width - 36)
        height = max(260, event.height - 134)
        self.workspace_canvas.itemconfigure(self.header_window, width=width)
        self.workspace_canvas.itemconfigure(self.report_window, width=width, height=height)

    def _add_file_row(self, parent: ttk.Frame, label: str, variable: tk.StringVar, command, row: int) -> None:
        ttk.Label(parent, text=label, style="Muted.TLabel", font=("Segoe UI Semibold", 8)).grid(
            row=row * 2,
            column=0,
            columnspan=2,
            sticky=tk.W,
            pady=(0 if row == 0 else 10, 4),
        )
        entry = ttk.Entry(parent, textvariable=variable, state="readonly")
        entry.grid(row=row * 2 + 1, column=0, sticky=tk.EW, padx=(0, 8))
        ttk.Button(parent, text="Browse", command=command).grid(row=row * 2 + 1, column=1)
        parent.columnconfigure(0, weight=1)

    def _add_setting_row(self, parent: ttk.Frame, label: str, variable: tk.StringVar, hint: str, row: int) -> None:
        ttk.Label(parent, text=label, style="Muted.TLabel", font=("Segoe UI Semibold", 8)).grid(
            row=row * 2,
            column=0,
            sticky=tk.W,
            pady=(0 if row == 0 else 10, 4),
        )
        ttk.Entry(parent, textvariable=variable, width=16).grid(row=row * 2 + 1, column=0, sticky=tk.EW)
        ttk.Label(parent, text=hint, style="Muted.TLabel").grid(row=row * 2 + 1, column=1, sticky=tk.W, padx=(8, 0))
        parent.columnconfigure(0, weight=1)

    @staticmethod
    def _clean_display_name(path: str) -> str:
        return Path(path).name.replace("_", " ")

    def _choose_source(self) -> None:
        path = filedialog.askopenfilename(title="Choose source video", filetypes=self._video_filetypes())
        if path:
            self.source_path = path
            self.source_display.set(self._clean_display_name(path))

    def _choose_encoded(self) -> None:
        path = filedialog.askopenfilename(title="Choose encoded video", filetypes=self._video_filetypes())
        if path:
            self.encoded_path = path
            self.encoded_display.set(self._clean_display_name(path))

    @staticmethod
    def _video_filetypes() -> List[Tuple[str, str]]:
        return [
            ("Video files", "*.mp4 *.mov *.mkv *.avi *.webm *.m4v"),
            ("All files", "*.*"),
        ]

    def _start_analysis(self) -> None:
        self.analyze_button.configure(state=tk.DISABLED)
        self.status_text.set("Analyzing segment. This may take a moment for high-resolution files.")
        self._set_report_text("")

        worker = threading.Thread(target=self._run_analysis_thread, daemon=True)
        worker.start()

    def _run_analysis_thread(self) -> None:
        try:
            result = analyze_videos(
                source_path=self.source_path,
                encoded_path=self.encoded_path,
                start_time=self.start_time.get(),
                segment_duration=self.segment_duration.get(),
                sample_count=int(self.sample_count.get()),
            )
            report = format_analysis_report(result)
            self.root.after(0, lambda: self._analysis_succeeded(report))
        except Exception as exc:  # keep GUI responsive and return a clean error message
            details = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            self.root.after(0, lambda: self._analysis_failed(details))

    def _analysis_succeeded(self, report: str) -> None:
        self._set_report_text(report)
        self.status_text.set("Analysis complete.")
        self.analyze_button.configure(state=tk.NORMAL)

    def _analysis_failed(self, details: str) -> None:
        self.status_text.set("Analysis failed.")
        self.analyze_button.configure(state=tk.NORMAL)
        messagebox.showerror("Analysis Error", details)

    def _set_report_text(self, text: str) -> None:
        self.report_text.configure(state=tk.NORMAL)
        self.report_text.delete("1.0", tk.END)
        self.report_text.insert(tk.END, text)
        self.report_text.configure(state=tk.NORMAL)

    def _save_report(self) -> None:
        report = self.report_text.get("1.0", tk.END).strip()
        if not report:
            messagebox.showinfo("No Report", "Run an analysis before saving a report.")
            return

        path = filedialog.asksaveasfilename(
            title="Save analysis report",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if not path:
            return
        Path(path).write_text(report, encoding="utf-8")
        self.status_text.set("Report saved.")

    def _clear_report(self) -> None:
        self._set_report_text("")
        self.status_text.set("Report cleared.")


def run_cli(args: argparse.Namespace) -> int:
    result = analyze_videos(
        source_path=args.source,
        encoded_path=args.encoded,
        start_time=args.start,
        segment_duration=args.duration,
        sample_count=args.samples,
    )
    report = format_analysis_report(result)
    print(report)

    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"\nReport saved to: {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare compression and visual fidelity loss between two videos.")
    parser.add_argument("--source", help="Path to the original source video.")
    parser.add_argument("--encoded", help="Path to the encoded/compressed video.")
    parser.add_argument("--start", default="0", help="Segment start time in seconds, MM:SS, or HH:MM:SS. Default: 0")
    parser.add_argument("--duration", default="15", help="Segment duration in seconds. Default: 15")
    parser.add_argument("--samples", type=int, default=30, help="Number of frame samples to compare. Default: 30")
    parser.add_argument("--output", help="Optional path to save the text report.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    cli_mode = bool(args.source or args.encoded)
    if cli_mode:
        if not args.source or not args.encoded:
            parser.error("--source and --encoded are both required in CLI mode.")
        return run_cli(args)

    if tk is None:
        raise RuntimeError("Tkinter is unavailable. Use CLI mode or install Tkinter for your Python distribution.")

    root = tk.Tk()
    app = CompressionAnalyzerApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
