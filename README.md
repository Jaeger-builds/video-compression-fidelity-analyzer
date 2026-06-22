# Video Compression Fidelity Analyzer

A desktop tool that helps video creators compare an original video against an exported version to see how much size was saved and how much visual quality may have been lost.

![Analysis report example](demonstration/Sample%20Screenshot%20Analysis%20Report.jpg)

When testing video formats, bitrates, and export settings, file size alone is not enough information about the visual quality of a video after compression. This application gives creators a quick way to compare the same segment from two videos and judge whether the smaller export still holds up visually.

[Watch the demonstration video](demonstration/Video%20Fidelity%20Analyzer%20Demonstration%20Video.mp4)

## Built for Export Testing

The app lets the user select a source video, select an encoded version, choose a start time, and analyze a short segment such as 10 seconds. This makes it easier to test different exports without watching entire videos repeatedly.

![Custom settings example](demonstration/Sample%20Screenshot%20Custom%20Settings.jpg)

## Compression and Quality Estimates

The analyzer calculates file-size reduction, compression ratio, and visual comparison scores using MSE, PSNR, and SSIM. These metrics help estimate subtle visual differences that may be difficult to notice immediately, especially when comparing multiple compressed exports.

![Compression estimate example](demonstration/Sample%20Screenshot%20Video%20Compression%20Estimate.jpg)

## Designed for Practical Comparison

Video exports often involve tradeoffs between storage size, upload speed, and visual clarity. This tool helps make those tradeoffs easier to see by turning a selected video segment into a readable report.

## Features

* Compares an original video against an encoded version
* Supports custom start time, duration, and frame sample count
* Calculates file-size reduction and compression ratio
* Estimates visual fidelity loss with frame-level comparison
* Uses MSE, PSNR, and SSIM for objective quality metrics
* Includes a desktop GUI and command-line mode
* Saves analysis reports as text files

## Tech Stack

Python, Tkinter, OpenCV, NumPy, scikit-image

## Run

On Windows, double-click:

```bash
Launch App.bat