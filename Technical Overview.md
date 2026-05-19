# Technical Overview

Video Compression Fidelity Analyzer is a Python application that evaluates compression tradeoffs between an original video and an encoded version of the same video.

## Core Components

- **Tkinter GUI:** Provides a simple interface for selecting videos, setting segment parameters, running analysis, and saving reports.
- **Command-line interface:** Supports repeatable testing through arguments for source file, encoded file, start time, duration, sample count, and output path.
- **OpenCV video decoding:** Reads video metadata and sampled frames from both files.
- **NumPy frame processing:** Normalizes frame dimensions and calculates pixel-level differences.
- **scikit-image SSIM:** Calculates structural similarity to estimate perceptual visual fidelity.
- **Report generator:** Converts raw measurements into a readable plain-text analysis.

## Analysis Flow

1. Validate the selected source and encoded video paths.
2. Parse the requested start time and duration.
3. Read video metadata such as duration, resolution, FPS, and file size.
4. Generate evenly spaced timestamps across the selected segment.
5. Extract matching frames from the source and encoded videos.
6. Resize encoded frames when needed so frame dimensions match.
7. Calculate MSE, PSNR, and SSIM for each sampled pair.
8. Average the frame-level results.
9. Calculate file-size reduction and compression ratio.
10. Generate a readable text report.

## Practical Use Case

The tool helps evaluate whether a compressed export preserves enough visible quality to justify the storage savings. This is useful when testing export settings, comparing bitrate targets, or validating media delivery settings.
