# AIFS Forecasting Demo

> [!NOTE]
> This repo is for demonstration purposes only. It does not aspire to be a maintained package. If you want to build on top of it, fork this repo and modify it to your needs.

License: Apache 2.0

Some of the code has been adapted from an [ECWMF Notebook](https://huggingface.co/ecmwf/aifs-single-1.0) under the Apache 2.0 license.

## Overview

This demo runs AIFS (AI Forecasting System) ETL jobs and forecasts using local filesystem storage with icechunk. No earthmover account is required. The system can run on both CUDA-enabled systems and CPU-only systems (like MacBook M4).

## Prerequisites

1. **Python 3.12+** with pip
2. **Coiled account** for distributed computing (free tier available)
3. **Optional**: CUDA for GPU acceleration (will fall back to CPU if not available)

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd aifs-demo
```

2. Install local dependencies:
```bash
pip install torch torchvision
```

3. Create the Coiled software environments:
```bash
python create_software_environments.py
```

## Usage

This code is packaged as a command-line script.

### ETL (Data Ingestion)

```bash
# Ingest initial conditions data for a date range
python main.py ingest 2025-01-01 2025-01-02 --output-dir ./aifs-data/initial-conditions
```

**Options:**
- `--output-dir`: Local directory to store data (default: `./aifs-data/initial-conditions`)

### Forecasting

```bash
# Run forecasts using ingested data
python main.py forecast 2025-01-01 2025-01-02 --ic-dir ./aifs-data/initial-conditions --output-dir ./aifs-data/forecasts
```

**Options:**
- `--ic-dir`: Directory containing initial conditions data (default: `./aifs-data/initial-conditions`)
- `--output-dir`: Local directory to store forecast outputs (default: `./aifs-data/forecasts`)

## How It Works

### Data Flow

1. **ETL Process**: 
   - Downloads ECMWF OpenData for specified date range
   - Regrids data to N320 resolution
   - Stores in local zarr format using icechunk

2. **Forecast Process**:
   - Loads initial conditions from local storage
   - Runs AIFS model inference (or simplified forecast if full model unavailable)
   - Stores forecast outputs in local zarr format

### Storage

- **Local filesystem**: All data is stored locally in zarr format
- **No cloud dependencies**: Works without earthmover/arraylake accounts
- **Scalable**: Can use Coiled for distributed processing

### Device Support

- **CUDA**: Full AIFS model inference when CUDA is available
- **CPU**: Simplified forecast with synthetic data evolution
- **Auto-detection**: Automatically detects and uses available hardware

## Example Workflow

```bash
# 1. Create software environments (one-time setup)
python create_software_environments.py

# 2. Ingest initial conditions
python main.py ingest 2025-01-01 2025-01-02 --output-dir ./test-data

# 3. Run forecasts
python main.py forecast 2025-01-01 2025-01-02 --ic-dir ./test-data --output-dir ./test-forecasts

# 4. Check results
ls -la ./test-forecasts/
```

## Data Format

- **Input**: ECMWF OpenData in GRIB format
- **Storage**: Zarr v3 format with local filesystem backend
- **Output**: Xarray datasets with temperature forecasts

## Troubleshooting

### Common Issues

1. **Missing dependencies**: Install required packages with `pip install torch torchvision`
2. **CUDA not available**: System will automatically fall back to CPU
3. **Coiled connection issues**: Check your Coiled account and credentials
4. **Memory issues**: Reduce date range or use smaller grid resolution

### Performance

- **ETL**: ~1-2 minutes per day of data
- **Forecast**: ~30 seconds per forecast (CPU), ~5 seconds (CUDA)
- **Storage**: ~100MB per day of initial conditions, ~50MB per forecast

## Limitations

- Simplified forecast when full AIFS model is unavailable
- Limited to temperature field in demonstration
- Requires internet connection for data download
- Coiled account needed for distributed processing

## Contributing

This is a demonstration repository. For production use, please fork and adapt to your specific needs.
