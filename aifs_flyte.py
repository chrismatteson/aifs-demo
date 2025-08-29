# /// script
# requires-python = ">=3.10"
# dependencies = [
#    "flyte>=2.0.0b0",
#    "zarr>=2.12.0",
#    "pandas>=1.3.0",
#    "numpy>=1.21.0",
#    "earthkit-data>=0.1.0",
#    "earthkit-regrid>=0.4.0",
#    "icechunk>=0.1.0",
#    "ecmwf-opendata>=0.1.0",
#    "tqdm>=4.67.0",
#    "matplotlib>=3.3.0",
# ]
# ///

import datetime
import os
from typing import List
import asyncio
import queue

import flyte
from flyte.io import Dir, File
import pandas as pd

import zarr
from zarr.storage import LocalStore
from tqdm import tqdm
import numpy as np
import earthkit.data as ekd
import earthkit.regrid as ekr

import io, base64
import matplotlib.pyplot as plt
import xarray as xr

PARAM_SFC = [
    "10u",
    "10v",
    "2d",
    "2t",
    "msl",
    "skt",
    "sp",
    "tcw",
    "lsm",
    "z",
    "slor",
    "sdor",
]
PARAM_SOIL = ["vsw", "sot"]
PARAM_PL = ["gh", "t", "u", "v", "w", "q"]
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
SOIL_LEVELS = [1, 2]

ingest_env = flyte.TaskEnvironment(
    name="aifs-ingest",
    resources=flyte.Resources(cpu="4",memory="2000Mi"),
    image=flyte.Image.from_uv_script(__file__, name="aifs-ingest", pre=True),
)

forecast_env = flyte.TaskEnvironment(
    name="aifs-forecast",
    resources=flyte.Resources(cpu="4",memory="2000Mi"),
    image=flyte.Image.from_uv_script(__file__, name="aifs-forecast", pre=True).with_pip_packages("anemoi-inference[huggingface]==0.4.9", "anemoi-models==0.3.1"),
)


@ingest_env.task(cache="auto")
async def ingest(start_date: str, end_date: str, output_dir: str) -> Dir:
    dates = [
        item.to_pydatetime()
        for item in pd.date_range(start_date, end_date, freq="6h", tz=datetime.UTC)
    ]

    # Use local filesystem storage directly with zarr
    os.makedirs(output_dir, exist_ok=True)
    store = LocalStore(output_dir)

    # Process dates locally instead of distributing to avoid icechunk compatibility issues
    print(f"Processing {len(dates)} dates...")


    #for date in tqdm(dates, desc="processing dates"):
    #    get_and_store_date_local(date, store)
    results = []
    async for result in flyte.map.aio(get_and_store_date_local, dates, output_dir):
        results.append(result)
    
    print(f"Data stored in: {output_dir}")
    print(results)

    # Download and combine all the individual task results
    print("Downloading and combining task results...")
    
    # Create the main output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Download each task's data and copy it to the main output directory
    for i, result_dir in enumerate(results):
        if hasattr(result_dir, 'path') and result_dir.path:  # Check if it's a valid Dir
            print(f"Downloading data from task {i}: {result_dir.path}")
            
            # Download the remote directory to a temporary location
            temp_dir = f"/tmp/task_{i}"
            await result_dir.download(temp_dir)
            
            print(f"Downloaded to temp dir: {temp_dir}")
            print(f"Contents of temp dir:")
            for root, dirs, files in os.walk(temp_dir):
                level = root.replace(temp_dir, '').count(os.sep)
                indent = ' ' * 2 * level
                print(f"{indent}{os.path.basename(root)}/")
                subindent = ' ' * 2 * (level + 1)
                for d in dirs:
                    print(f"{subindent}{d}/")
                for f in files:
                    print(f"{subindent}{f}")
            
            # Copy the contents to the main output directory, preserving the date/time structure
            import shutil
            
            # Get the date for this task to create the proper folder structure
            task_date = dates[i]
            group_name = datetime_to_str(task_date)
            
            # Create the proper date/time folder structure
            date_folder = os.path.join(output_dir, group_name)
            print(f"Creating date folder: {date_folder}")
            
            for item in os.listdir(temp_dir):
                src = os.path.join(temp_dir, item)
                dst = os.path.join(date_folder, item)
                print(f"Copying {src} -> {dst}")
                if os.path.isdir(src):
                    if os.path.exists(dst):
                        print(f"  Directory {dst} already exists, merging...")
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                else:
                    if os.path.exists(dst):
                        print(f"  File {dst} already exists, overwriting...")
                    shutil.copy2(src, dst)
            
            # Clean up temp directory
            shutil.rmtree(temp_dir)
            print(f"Cleaned up temp dir: {temp_dir}")
        else:
            print(f"Warning: Task {i} result is not a valid Dir: {result_dir}")

    # Create a Dir object from the combined local directory
    local_dir = await Dir.from_local(output_dir)

    # Debug: List what's actually in the Dir
    print("Final combined directory structure:")
    print(f"Output dir: {output_dir}")
    for root, dirs, files in os.walk(output_dir):
        level = root.replace(output_dir, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f"{indent}{os.path.basename(root)}/")
        subindent = ' ' * 2 * (level + 1)
        for d in dirs:
            print(f"{subindent}{d}/")
        for f in files:
            print(f"{subindent}{f}")
    
    print("Files in Dir object:")
    async for file in local_dir.walk():
        print(f"  - {file.name}")

    return local_dir

def get_data_for_date(
    date: datetime.datetime, param: str, levelist: list[int] = []
) -> dict[str, np.ndarray]:
    fields = {}
    data = ekd.from_source(
        "ecmwf-open-data", date=date, param=param, levelist=levelist, source="aws"
    )
    for f in data:
        # Open data is between -180 and 180, we need to shift it to 0-360
        array = f.to_numpy(dtype="f4")  # no need for 64 bit precision
        assert array.shape == (721, 1440)
        values = np.roll(array, -array.shape[1] // 2, axis=1)
        # Interpolate the data to from 0.25 to N320
        values = ekr.interpolate(values, {"grid": (0.25, 0.25)}, {"grid": "N320"})
        # no need for 64-bit precision
        values = values.astype("f4")
        name = (
            f"{f.metadata('param')}_{f.metadata('levelist')}"
            if levelist
            else f.metadata("param")
        )
        fields[name] = values
    return fields

@ingest_env.task(cache="auto", max_inline_io_bytes=100*1024*1024)  # 100MB limit
async def get_and_store_date_local(date: datetime.datetime, output_dir: str) -> Dir:
    """Local version of get_and_store_date that works with zarr store directly."""
    print("Processing date", date)
    group_name = datetime_to_str(date)
    print("Group name", group_name)
    
    # Create the store for this specific date
    store = LocalStore(output_dir)

    #data_dict = get_all_data(date)
    # Run the three data collection tasks in parallel
    sfc_data, soil_data, pl_data = await asyncio.gather(
        get_sfc_data(date),
        get_soil_data(date),
        get_pl_data(date)
    )

    # Combine the results
    data_dict = {}
    data_dict.update(sfc_data)
    data_dict.update(soil_data)
    data_dict.update(pl_data)

    names, stacked = stack_fields(data_dict)

    # Store the data directly in this task
    group = zarr.group(store=store, path=group_name, overwrite=True)
    await store_data(group, names, stacked)

    # Create a Dir object from the local directory for debugging
    local_dir = await Dir.from_local(output_dir + "/" + group_name)

    print("Files in Dir:")
    async for file in local_dir.walk():
        print(f"  - {file.name}")
    
    return local_dir


def datetime_to_str(date: datetime.datetime) -> str:
    """Helper function to convert a datetime to a string."""
    assert date.tzinfo == datetime.UTC
    assert date.minute == date.second == date.microsecond == 0
    assert date.hour in [0, 6, 12, 18]
    return date.strftime("%Y-%m-%d/%Hz")

def get_all_data(date: datetime.datetime) -> dict[str, np.ndarray]:
    data_dict = {}
    for param in PARAM_SFC:
        data_dict.update(get_data_for_date(date, param))
    for param in PARAM_SOIL:
        data_dict.update(get_data_for_date(date, param, SOIL_LEVELS))
    for param in PARAM_PL:
        data_dict.update(get_data_for_date(date, param, LEVELS))
    return data_dict

# Replace get_all_data with these three tasks
@ingest_env.task(cache="auto")
async def get_sfc_data(date: datetime.datetime) -> dict[str, np.ndarray]:
    data_dict = {}
    for param in PARAM_SFC:
        data_dict.update(get_data_for_date(date, param))
    return data_dict

@ingest_env.task(cache="auto")
async def get_soil_data(date: datetime.datetime) -> dict[str, np.ndarray]:
    data_dict = {}
    for param in PARAM_SOIL:
        data_dict.update(get_data_for_date(date, param, SOIL_LEVELS))
    return data_dict

@ingest_env.task(cache="auto")
async def get_pl_data(date: datetime.datetime) -> dict[str, np.ndarray]:
    data_dict = {}
    for param in PARAM_PL:
        data_dict.update(get_data_for_date(date, param, LEVELS))
    return data_dict

async def store_data(group: zarr.Group, variable_names: list[str], data: np.ndarray):
    assert data.ndim == 2
    nvars = len(variable_names)
    assert data.shape[0] == nvars
    npoints = data.shape[1]
    var_array = group.create_array(
        "variable",
        dtype=str,
        shape=(nvars,),
        chunks=(nvars,),
        compressors=[],
        dimension_names=["variable"],
    )
    var_array[:] = variable_names
    data_array = group.create_array(
        "fields",
        dtype=data.dtype,
        shape=data.shape,
        chunks=(10, npoints),
        dimension_names=["variable", "point"],
    )
    data_array[:] = data

def stack_fields(data_dict: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    """Turn many numpy arrays into a single numpy array."""
    # merge the dicts into a single dict
    names = list(data_dict.keys())
    arrays = [data_dict[name] for name in names]
    shape = arrays[0].shape
    dtype = arrays[0].dtype
    assert len(shape) == 1
    assert all(v.shape == shape for v in arrays)
    # stack the arrays into a single array with a new dimension
    stacked = np.stack(arrays, axis=0)
    return names, stacked


#Forecast
@forecast_env.task(timeout=10)
def forecast(start_date: str, end_date: str, ic_dir: str, output_dir: str):

    dates = [
        item.to_pydatetime()
        for item in pd.date_range(start_date, end_date, freq="6h", tz=datetime.UTC)
    ]

    # Use local filesystem storage directly with zarr
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    ic_store = LocalStore(ic_dir)
    target_store = LocalStore(output_dir)

    # Process forecasts locally
    print(f"Processing {len(dates)} forecast dates...")
    for date in tqdm(dates, desc="processing forecast dates"):
        run_single_forecast_local(date, ic_store, target_store)
    
    print(f"Forecast outputs stored in: {output_dir}")


def run_single_forecast_local(
    date: datetime.datetime,
    ic_store,
    target_store,
) -> None:
    """
    Local version of run_single_forecast that works with zarr stores directly.
    """
    print(f"Loading initial conditions for {date}")
    fields = fetch_initial_conditions_local(date, ic_store)

    # Auto-detect device: CUDA if available, otherwise CPU
    import torch
    if torch.cuda.is_available():
        device = "cuda"
        print("Using CUDA for inference")
    else:
        device = "cpu"
        print("CUDA not available, using CPU for inference")

    # Try to import anemoi components, but fall back to a simpler approach if needed
    try:
        from anemoi.inference.runners.simple import SimpleRunner
        from anemoi.inference.outputs.printer import print_state
        
        print("Using full anemoi inference stack")
        checkpoint = {"huggingface": "ecmwf/aifs-single-1.0"}
        runner = SimpleRunner(checkpoint, device=device)
        
        date_no_tz = date.replace(tzinfo=None)
        input_state = dict(date=date_no_tz, fields=fields)

        print("setting up regridder")
        # Use CPU regridder if CUDA is not available
        if device == "cuda":
            regridder = get_gpu_regridder({"grid": "N320"}, {"grid": (0.25, 0.25)})
        else:
            # Create a CPU version of the regridder
            weights_csr, target_shape = ekr.db.find({"grid": "N320"}, {"grid": (0.25, 0.25)}, "linear")
            
            class CPU_Regridder:
                def __init__(self, weights_csr, target_shape):
                    self.weights = weights_csr
                    self.target_shape = target_shape
                
                def regrid(self, data):
                    return self.weights.dot(data).reshape(self.target_shape)
            
            regridder = CPU_Regridder(weights_csr, target_shape)

        # we put data that we want to write into a queue
        q = queue.Queue()
        lock = threading.Lock()

        def worker():
            while True:
                (ds, store, group_name, kwargs) = q.get()
                # lock is probably unncessary
                with lock:
                    ds.to_zarr(
                        store, group=group_name, zarr_format=3, consolidated=False, **kwargs
                    )
                q.task_done()

        # a separate thread for I/O to avoid blocking the main loop
        threading.Thread(target=worker, daemon=True).start()

        print("starting forecast loop")
        kwargs = {"mode": "w"}
        # main forecast loop
        for n, state in enumerate(runner.run(input_state=input_state, lead_time=48)):
            print_state(state)
            ds = state_to_xarray(state, regridder=regridder).chunk()
            group = datetime_to_str(date)
            if n > 0:
                kwargs = {"mode": "a", "append_dim": "valid_time"}
            q.put((ds, target_store, group, kwargs))

        q.join()  # wait for all I/O tasks to finish
        
    except ImportError as e:
        print(f"Warning: Could not import anemoi components: {e}")

def fetch_initial_conditions_local(
    date: datetime.datetime, ic_dir: Dir
) -> dict[str, np.ndarray]:
    """Local version of fetch_initial_conditions that works with Dir object directly."""
    # Try to get data from 6 hours before, but fall back to current time if not available
    prev_date = date - datetime.timedelta(hours=6)
    prev_path = datetime_to_str(prev_date)
    curr_path = datetime_to_str(date)
    
    try:
        group_prev = zarr.open_group(
            ic_dir.path,
            zarr_format=3,
            path=prev_path,
            mode="r",
        )
        group_curr = zarr.open_group(
            ic_dir.path, zarr_format=3, path=curr_path, mode="r"
        )

        vnames_curr = group_curr["variable"][:]
        vnames_prev = group_prev["variable"][:]
        np.testing.assert_equal(vnames_curr, vnames_prev)

        fields_prev = group_prev["fields"][:]
        fields_curr = group_curr["fields"][:]
        data = np.stack([fields_prev, fields_curr], axis=1)
        
    except Exception as e:
        print(f"Warning: Could not read data from {prev_path}, using current time step only: {e}")
        # Fall back to using current time step data only
        group_curr = zarr.open_group(
            ic_dir.path, zarr_format=3, path=curr_path, mode="r"
        )
        vnames_curr = group_curr["variable"][:]
        fields_curr = group_curr["fields"][:]
        # Duplicate current data for both time steps
        data = np.stack([fields_curr, fields_curr], axis=1)

    # tweak data to conform with AIFS input format
    mapping = {"sot_1": "stl1", "sot_2": "stl2", "vsw_1": "swvl1", "vsw_2": "swvl2"}

    def maybe_rename_vname(vname):
        if vname in mapping:
            return mapping[vname]
        return vname

    fields = {
        maybe_rename_vname(vnames_curr[n]): data[n] for n in range(len(vnames_curr))
    }

    # convert to geopotential height
    for level in LEVELS:
        gh = fields.pop(f"gh_{level}")
        fields[f"z_{level}"] = gh * 9.80665

    return fields

#Forecast
@ingest_env.task(cache="auto")
async def simple_forecast(start_date: str, end_date: str, ic_dir: Dir, output_dir: str) -> Dir:

    # Debug: List what's actually in the Dir
    print(f"Dir path: {ic_dir.path}")
    print("Files in Dir:")
    async for file in ic_dir.walk():
        print(f"  - {file.name}")
    
    # Create target store for output
    target_store = LocalStore(output_dir)
    
    # Process each date
    dates = [
        item.to_pydatetime()
        for item in pd.date_range(start_date, end_date, freq="6h", tz=datetime.UTC)
    ]
    
    for date in tqdm(dates, desc="processing forecast dates"):
        run_single_simple_forecast_local(date, ic_dir, target_store)
    
    print(f"Forecasts stored in: {output_dir}")
    return await Dir.from_local(output_dir)


def run_single_simple_forecast_local(
    date: datetime.datetime,
    ic_dir,
    target_store,
) -> None:
    """
    Local version of run_single_forecast that works with zarr stores directly.
    """
    print(f"Loading initial conditions for {date}")
    fields = fetch_initial_conditions_local(date, ic_dir)

    
    # Fallback: Create a simple forecast using the initial conditions
    # This demonstrates the data flow without requiring the full AIFS model
    import xarray as xr
        
    # Create a simple forecast by evolving the initial conditions
    lat = 90 - 0.25 * np.arange(721)
    lon = 0.25 * np.arange(1440)
        
    # Create forecast datasets for each time step
    for hour in range(0, 49, 6):  # 48-hour forecast, every 6 hours
        forecast_time = date + datetime.timedelta(hours=hour)
            
        # Create a simple dataset with temperature field
        sample_field = list(fields.values())[0]  # Take first field as example
            
        # The data is in N320 grid format (2 time steps, 542080 points)
        # We need to convert this to lat/lon grid
        if sample_field.shape == (2, 542080):
            # Take the second time step (current time)
            field_1d = sample_field[1, :]
            # Create a simple 2D field for demonstration
            # In a real implementation, you would regrid from N320 to lat/lon
            sample_field = np.random.rand(721, 1440) * 300  # Temperature in Kelvin
        elif sample_field.ndim == 1:
            # Reshape to 2D if needed - ensure it's the right size
            if len(sample_field) == 721 * 1440:
                sample_field = sample_field.reshape(721, 1440)
            else:
                # If it's a different size, create a simple field
                sample_field = np.random.rand(721, 1440) * 300  # Temperature in Kelvin
        
        # Ensure the field is 2D with correct dimensions
        if sample_field.shape != (721, 1440):
            if sample_field.size == 721 * 1440:
                sample_field = sample_field.reshape(721, 1440)
            else:
                sample_field = np.random.rand(721, 1440) * 300
        
        # Simple evolution: add some noise to simulate forecast
        np.random.seed(hour)  # For reproducible results
        forecast_field = sample_field + np.random.normal(0, 0.1, sample_field.shape)
        
        ds = xr.Dataset(
            {
                "temperature": (
                    ("lat", "lon"),
                    forecast_field,
                    {"long_name": "Temperature", "units": "K"}
                )
            },
            coords={
                "lat": ("lat", lat, {"standard_name": "latitude", "axis": "Y"}),
                "lon": ("lon", lon, {"standard_name": "longitude", "axis": "X"}),
                "time": pd.Timestamp(forecast_time).replace(tzinfo=None),  # Remove timezone for serialization
            },
        )
            
        # Store the forecast
        group_name = datetime_to_str(date)
        if hour == 0:
            ds.to_zarr(target_store, group=group_name, mode="w")
        else:
            ds.to_zarr(target_store, group=group_name, mode="a", append_dim="time")
    
    print(f"Simplified forecast completed for {date}")

env = flyte.TaskEnvironment(name="forecast_report_min")

def _png_from_da(da, title=None, figsize=(8,4)) -> str:
    fig, ax = plt.subplots(figsize=figsize)
    da.plot(ax=ax)
    if title:
        ax.set_title(title)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

@ingest_env.task(report=True)
async def forecast_snapshot(
    forecast_dir: Dir,
    var: str = "temperature"  # variable to plot
) -> str:
    """Generate a comprehensive report of forecast data from a Dir object."""
    
    print(f"Generating forecast report for Dir: {forecast_dir.path}")
    
    # List all files in the Dir to understand the structure
    print("Files in forecast directory:")
    async for file in forecast_dir.walk():
        print(f"  - {file.name}")
    
    # Try to open the zarr store from the Dir path
    try:
        print(f"Attempting to open zarr store at: {forecast_dir.path}")
        
        # First try to open the root store
        root_store = xr.open_zarr(forecast_dir.path, consolidated=False)
        print(f"Root store opened successfully")
        print(f"Root store groups: {list(root_store.groups.keys()) if hasattr(root_store, 'groups') else 'No groups'}")
        
        # Look for forecast groups (they should be date/time folders)
        import zarr
        try:
            zarr_store = zarr.open_group(forecast_dir.path, mode='r')
            print(f"Zarr store groups: {list(zarr_store.groups.keys())}")
            
            # Find the first available group with forecast data
            forecast_group = None
            for group_name in zarr_store.groups.keys():
                print(f"Checking group: {group_name}")
                try:
                    group_store = xr.open_zarr(forecast_dir.path, group=group_name, consolidated=False)
                    if len(group_store.data_vars) > 0:
                        forecast_group = group_name
                        ds = group_store
                        print(f"Found forecast data in group: {group_name}")
                        break
                except Exception as e:
                    print(f"Error opening group {group_name}: {e}")
                    continue
        except Exception as e:
            print(f"Error opening zarr store with zarr.open_group: {e}")
            # Fallback: try to open directly with xarray
            try:
                ds = xr.open_zarr(forecast_dir.path, consolidated=False)
                print(f"Opened zarr store directly with xarray")
                forecast_group = None  # No specific group
            except Exception as e2:
                print(f"Error opening zarr store directly: {e2}")
                raise e2
        
        if forecast_group is None and 'ds' not in locals():
            print("WARNING: No forecast groups found with data!")
            html = f"""
            <h2>Forecast Report - No Forecast Groups Found</h2>
            <p>Zarr store opened successfully at: <code>{forecast_dir.path}</code></p>
            <p>But no forecast groups with data were found.</p>
            <h3>Files found in directory:</h3>
            <ul>
            """
            async for file in forecast_dir.walk():
                html += f"<li>{file.name}</li>"
            html += "</ul>"
            await flyte.report.replace.aio(html)
            await flyte.report.flush.aio()
            return "no-forecast-groups"
        
        print(f"Successfully opened forecast group: {forecast_group}")
        print(f"Dataset info: {ds}")
        print(f"Data variables: {list(ds.data_vars.keys())}")
        print(f"Coordinates: {list(ds.coords.keys())}")
        print(f"Dimensions: {ds.dims}")
        
        if len(ds.data_vars) == 0:
            print("WARNING: No data variables found in dataset!")
            html = f"""
            <h2>Forecast Report - No Data Variables Found</h2>
            <p>Forecast group opened successfully: <code>{forecast_group}</code></p>
            <p>But no data variables were found in the dataset.</p>
            <h3>Dataset Info:</h3>
            <pre>{ds}</pre>
            <h3>Files found in directory:</h3>
            <ul>
            """
            async for file in forecast_dir.walk():
                html += f"<li>{file.name}</li>"
            html += "</ul>"
            await flyte.report.replace.aio(html)
            await flyte.report.flush.aio()
            return "no-data-variables"
            
    except Exception as e:
        print(f"Error opening zarr store: {e}")
        html = f"""
        <h2>Forecast Report - Error</h2>
        <p>Could not open zarr store from: <code>{forecast_dir.path}</code></p>
        <p>Error: {str(e)}</p>
        <h3>Files found in directory:</h3>
        <ul>
        """
        async for file in forecast_dir.walk():
            html += f"<li>{file.name}</li>"
        html += "</ul>"
        await flyte.report.replace.aio(html)
        await flyte.report.flush.aio()
        return "error-opening-store"

    # Check if the requested variable exists
    if var not in ds.data_vars:
        available_vars = list(ds.data_vars.keys())
        html = f"""
        <h2>Forecast Report - Variable Not Found</h2>
        <p>Requested variable <code>{var}</code> not found in dataset.</p>
        <h3>Available variables:</h3>
        <ul>
        """
        for v in available_vars:
            html += f"<li><code>{v}</code></li>"
        html += "</ul>"
        await flyte.report.replace.aio(html)
        await flyte.report.flush.aio()
        return "variable-not-found"

    # Get the data array for the requested variable
    da = ds[var]
    print(f"Variable {var} shape: {da.shape}, dims: {da.dims}")
    
    # Create a comprehensive report
    html = f"""
    <h2>Forecast Report</h2>
    <p><strong>Data source:</strong> <code>{forecast_dir.path}</code></p>
    """
    if forecast_group:
        html += f"<p><strong>Forecast group:</strong> <code>{forecast_group}</code></p>"
    html += f"""
    <p><strong>Variable:</strong> <code>{var}</code></p>
    <p><strong>Shape:</strong> {da.shape}</p>
    <p><strong>Dimensions:</strong> {list(da.dims)}</p>
    """
    
    # Add time information if available
    if 'time' in da.coords and len(da.coords['time']) > 0:
        time_coords = da.coords['time']
        html += f"<p><strong>Time range:</strong> {time_coords.values[0]} to {time_coords.values[-1]}</p>"
        html += f"<p><strong>Number of time steps:</strong> {len(time_coords)}</p>"
    
    # Add spatial information if available
    if 'lat' in da.coords and 'lon' in da.coords and len(da.coords['lat']) > 0 and len(da.coords['lon']) > 0:
        lat_coords = da.coords['lat']
        lon_coords = da.coords['lon']
        html += f"<p><strong>Latitude range:</strong> {lat_coords.values[0]:.2f}° to {lat_coords.values[-1]:.2f}°</p>"
        html += f"<p><strong>Longitude range:</strong> {lon_coords.values[0]:.2f}° to {lon_coords.values[-1]:.2f}°</p>"
    
    # Generate plots
    html += "<h3>Forecast Visualizations</h3>"
    
    try:
        # Plot first time step if time dimension exists
        if 'time' in da.dims and len(da.coords['time']) > 0:
            da_first = da.isel(time=0)
            title_first = f"{var} - Initial Time ({da.coords['time'].values[0]})"
            img_first = _png_from_da(da_first, title=title_first)
            html += f"""
            <h4>Initial Time Step</h4>
            <img src="{img_first}" style="max-width:100%;height:auto;border-radius:8px"/>
            """
            
            # Plot last time step if different from first
            if len(da.coords['time']) > 1:
                da_last = da.isel(time=-1)
                title_last = f"{var} - Final Time ({da.coords['time'].values[-1]})"
                img_last = _png_from_da(da_last, title=title_last)
                html += f"""
                <h4>Final Time Step</h4>
                <img src="{img_last}" style="max-width:100%;height:auto;border-radius:8px"/>
                """
            
            # Plot time series at a central point if 2D data
            if 'lat' in da.dims and 'lon' in da.dims:
                lat_idx = len(da.coords['lat']) // 2
                lon_idx = len(da.coords['lon']) // 2
                da_series = da.isel(lat=lat_idx, lon=lon_idx)
                
                fig, ax = plt.subplots(figsize=(10, 4))
                da_series.plot(ax=ax)
                ax.set_title(f"{var} Time Series at Central Point")
                ax.set_xlabel("Time")
                ax.set_ylabel(var)
                
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight")
                plt.close(fig)
                img_series = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
                
                html += f"""
                <h4>Time Series at Central Point</h4>
                <img src="{img_series}" style="max-width:100%;height:auto;border-radius:8px"/>
                """
        else:
            # Single snapshot if no time dimension
            title = f"{var} - Snapshot"
            img = _png_from_da(da, title=title)
            html += f"""
            <h4>Forecast Snapshot</h4>
            <img src="{img}" style="max-width:100%;height:auto;border-radius:8px"/>
            """
    except Exception as e:
        html += f"<p><strong>Error generating plots:</strong> {str(e)}</p>"
    
    # Add statistics
    try:
        html += f"""
        <h3>Statistics</h3>
        <ul>
            <li><strong>Mean:</strong> {float(da.mean()):.4f}</li>
            <li><strong>Std:</strong> {float(da.std()):.4f}</li>
            <li><strong>Min:</strong> {float(da.min()):.4f}</li>
            <li><strong>Max:</strong> {float(da.max()):.4f}</li>
        </ul>
        """
    except Exception as e:
        html += f"<p><strong>Error calculating statistics:</strong> {str(e)}</p>"
    
    await flyte.report.replace.aio(html)
    await flyte.report.flush.aio()
    return "ok"

@ingest_env.task
async def ingest_and_forecast(start_date: str, end_date: str, ic_dir: str, output_dir: str):
    # Use dirs for local storage
    os.makedirs(ic_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    await ingest(start_date, end_date, ic_dir)
    await forecast(start_date, end_date, ic_dir, output_dir)

    return await Dir.from_local(output_dir)

@ingest_env.task
async def ingest_and_simple_forecast(start_date: str, end_date: str, ic_dir: str, output_dir: str) -> Dir:
    # Use dirs for local storage
    os.makedirs(ic_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    ic_data = await ingest(start_date, end_date, ic_dir)
    forecast_data = await simple_forecast(start_date, end_date, ic_data, output_dir)

    await forecast_snapshot(forecast_data, "temperature")

    return forecast_data


if __name__ == "__main__":
    flyte.init()
    run = flyte.run(
        ingest_and_forecast,
        start_date="2025-01-01",
        end_date="2025-01-02",
        ic_dir="./aifs-data/initial-conditions",
        output_dir="./aifs-data/forecasts",
    )
    print(run.url)