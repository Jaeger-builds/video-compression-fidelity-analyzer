# Video Compression Fidelity Analyzer

A Python tool for comparing an original video against an encoded version to estimate compression savings and visual fidelity loss over a selected segment.

The app is built for video editors, creators, and technical users who want a fast way to judge whether an export is small enough without sacrificing too much visible quality.

## Features

- Desktop GUI built with Tkinter
- Command-line mode for repeatable tests
- Custom start time, duration, and frame sample count
- File-size reduction and compression-ratio calculation
- Frame-level comparison using MSE, PSNR, and SSIM
- Exportable text reports

## How It Works

The tool samples matching frames from the same timestamp range in both videos. It compares each source frame against the encoded frame, then summarizes the difference.

Compression is estimated from file-size reduction. Visual fidelity loss is estimated primarily through SSIM, with MSE and PSNR included for additional technical context.

For best results, both videos should start at the same moment visually, have the same duration, and contain the same frame sequence. Extra intro frames, black screens, cuts, or timing offsets can distort the results.

## Installation

Open PowerShell in the project folder:

```powershell
py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py app.py