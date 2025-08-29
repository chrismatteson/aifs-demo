# /// script
# requires-python = ">=3.10"
# dependencies = [
#    "flyte>=2.0.0b18",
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

cache = "auto"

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
    resources=flyte.Resources(cpu="4",memory="4000Mi",gpu="T4:1"),
    image=flyte.Image.from_uv_script(__file__, name="aifs-forecast", pre=True).with_pip_packages("anemoi-inference[huggingface]==0.4.9", "anemoi-models==0.3.1"),
)


@ingest_env.task(cache=cache)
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

@ingest_env.task(cache=cache, max_inline_io_bytes=100*1024*1024)  # 100MB limit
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
        get_sfc_data.override(resources=flyte.Resources(memory="500Mi"))(date),
        get_soil_data.override(resources=flyte.Resources(memory="500Mi"))(date),
        get_pl_data.override(resources=flyte.Resources(memory="500Mi"))(date)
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
@ingest_env.task(cache=cache)
async def get_sfc_data(date: datetime.datetime) -> dict[str, np.ndarray]:
    data_dict = {}
    for param in PARAM_SFC:
        data_dict.update(get_data_for_date(date, param))
    return data_dict

@ingest_env.task(cache=cache)
async def get_soil_data(date: datetime.datetime) -> dict[str, np.ndarray]:
    data_dict = {}
    for param in PARAM_SOIL:
        data_dict.update(get_data_for_date(date, param, SOIL_LEVELS))
    return data_dict

@ingest_env.task(cache=cache)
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
async def forecast(start_date: str, end_date: str, ic_dir: Dir, output_dir: str) -> Dir:

    dates = [
        item.to_pydatetime()
        for item in pd.date_range(start_date, end_date, freq="6h", tz=datetime.UTC)
    ]

    # Use local filesystem storage directly with zarr
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    target_store = LocalStore(output_dir)

    # Process forecasts locally
    print(f"Processing {len(dates)} forecast dates...")
    for date in tqdm(dates, desc="processing forecast dates"):
        run_single_forecast_local(date, ic_dir, target_store)
    
    print(f"Forecast outputs stored in: {output_dir}")
    return await Dir.from_local(output_dir)


def run_single_forecast_local(
    date: datetime.datetime,
    ic_dir: Dir,
    target_store,
) -> None:
    """
    Local version of run_single_forecast that works with zarr stores directly.
    """
    print(f"Loading initial conditions for {date}")
    fields = fetch_initial_conditions_local(date, ic_dir)

    # Auto-detect device: CUDA if available, otherwise CPU
    #import torch
    #if torch.cuda.is_available():
    #    device = "cuda"
    #    print("Using CUDA for inference")
    #else:
    #    device = "cpu"
    #    print("CUDA not available, using CPU for inference")

    # Try to import anemoi components, but fall back to a simpler approach if needed
    try:
        from anemoi.inference.runners.simple import SimpleRunner
        from anemoi.inference.outputs.printer import print_state
        
        print("Using full anemoi inference stack")
        checkpoint = {"huggingface": "ecmwf/aifs-single-1.0"}
        #runner = SimpleRunner(checkpoint, device=device)
        runner = SimpleRunner(checkpoint)
        
        date_no_tz = date.replace(tzinfo=None)
        input_state = dict(date=date_no_tz, fields=fields)

        print("setting up regridder")
        # Use CPU regridder if CUDA is not available
        #if device == "cuda":
        #tabbin in beceause I commented out other stuff
        regridder = get_gpu_regridder({"grid": "N320"}, {"grid": (0.25, 0.25)})
        #else:
            # Create a CPU version of the regridder
        #    weights_csr, target_shape = ekr.db.find({"grid": "N320"}, {"grid": (0.25, 0.25)}, "linear")
            
        #    class CPU_Regridder:
        #        def __init__(self, weights_csr, target_shape):
        #            self.weights = weights_csr
        #            self.target_shape = target_shape
                
        #        def regrid(self, data):
        #            return self.weights.dot(data).reshape(self.target_shape)
            
        #    regridder = CPU_Regridder(weights_csr, target_shape)

        # we put data that we want to write into a queue
        q = queue.Queue()
        #lock = threading.Lock()

        def worker():
            while True:
                (ds, store, group_name, kwargs) = q.get()
                # lock is probably unncessary
                #with lock:
                #tabbin in beceause I commented out other stuff
                ds.to_zarr(
                    store, group=group_name, zarr_format=3, consolidated=False, **kwargs
                )
                q.task_done()

        # a separate thread for I/O to avoid blocking the main loop
        import threading
        threading.Thread(target=worker, daemon=True).start()
        #worker()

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

def get_gpu_regridder(source_grid, target_grid, method="linear"):
    """Create a GPU regridder using weights the Earthkit regrid module.
    """

    # Note: import torch here to avoid having to have pytorch
    # installed in the environment by default.
    import torch

    class GPU_Regridder:

        def __init__(self, source_grid, target_grid, method="linear"):
            weights_csr, self.target_shape = ekr.db.find(
                source_grid, target_grid, method
            )
            self.weights = torch.sparse_csr_tensor(
                torch.from_numpy(weights_csr.indptr),
                torch.from_numpy(weights_csr.indices),
                torch.from_numpy(weights_csr.data),
                size=weights_csr.shape,
            ).cuda()

        def regrid(self, data):
            tensor = torch.from_numpy(data.astype("f8")).cuda()
            regridded = self.weights.matmul(tensor)
            return regridded.cpu().numpy().astype("f4").reshape(self.target_shape)

    return GPU_Regridder(source_grid, target_grid, method)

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
    var: str = "temperature"
) -> str:


    def _png_from_da(da, title=None, figsize=(8,4)) -> str:
        fig, ax = plt.subplots(figsize=figsize)
        da.plot(ax=ax)
        if title:
            ax.set_title(title)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    print(f"[report] Opening Zarr store from Dir: {forecast_dir.path}")

    # Use the Dir object directly - Flyte handles the remote storage
    # Download to a temporary local path for zarr access
    temp_dir = "/tmp/forecast_data"
    await forecast_dir.download(temp_dir)
    print(f"[report] Downloaded to: {temp_dir}")

    # Open the root as a Group (v3)
    root = zarr.open_group(temp_dir, mode="r", zarr_format=3)

    # Recursively enumerate group paths
    def iter_group_paths(group, prefix=""):
        # Include current group path first (root is "")
        yield prefix
        # group.groups() yields (name, subgroup) pairs in v3
        for name, sub in group.groups():
            subpath = f"{prefix}/{name}" if prefix else name
            yield from iter_group_paths(sub, subpath)

    # Find the first group that actually opens as a non-empty Dataset
    chosen_group = None
    ds = None
    for gpath in iter_group_paths(root):
        try:
            cand = xr.open_zarr(temp_dir, group=gpath if gpath else None, consolidated=False)
            if len(cand.data_vars) > 0:
                chosen_group = gpath or "(root)"
                ds = cand
                break
        except Exception as e:
            print(f"[report] Skipping group '{gpath}': {e}")
            continue

    if ds is None or len(ds.data_vars) == 0:
        # Nothing found → show a helpful debug page
        html = f"""
        <h2>Forecast Report - No Data Variables Found</h2>
        <p>Opened store: <code>{temp_dir}</code> (Zarr v3)</p>
        <p>Could not find a non-empty group.</p>
        <h3>Debug: First-level keys</h3>
        <ul>
        """
        # light listing just to help see the shape
        seen = set()
        async for f in forecast_dir.walk():
            head = f.name.split("/",1)[0]
            if head not in seen:
                seen.add(head)
                html += f"<li>{head}</li>"
            if len(seen) > 50:
                html += "<li>…</li>"
                break
        html += "</ul>"
        await flyte.report.replace.aio(html)
        await flyte.report.flush.aio()
        return "no-data-variables"

    print(f"[report] Using group: {chosen_group}")
    print(f"[report] Data variables: {list(ds.data_vars)}; coords: {list(ds.coords)}; dims: {dict(ds.dims)}")

    if var not in ds.data_vars:
        available = list(ds.data_vars)
        html = f"""
        <h2>Forecast Report - Variable Not Found</h2>
        <p>Requested <code>{var}</code> but dataset in <code>{chosen_group}</code> has:</p>
        <ul>{"".join(f"<li><code>{v}</code></li>" for v in available)}</ul>
        """
        await flyte.report.replace.aio(html)
        await flyte.report.flush.aio()
        return "variable-not-found"

    da = ds[var]

    # Build the HTML report
    html = f"""
    <h2>Forecast Snapshot</h2>
    <p><strong>Store:</strong> <code>{temp_dir}</code></p>
    <p><strong>Group:</strong> <code>{chosen_group}</code></p>
    <p><strong>Variable:</strong> <code>{var}</code></p>
    <p><strong>Shape:</strong> {tuple(da.shape)} | <strong>Dims:</strong> {list(da.dims)}</p>
    """

    # Time info
    if "time" in da.coords and da.sizes.get("time", 0) > 0:
        t0 = np.array(da.time.values[0]).tolist()
        t1 = np.array(da.time.values[-1]).tolist()
        html += f"<p><strong>Time range:</strong> {t0} → {t1} | steps: {da.sizes['time']}</p>"

    # Lat/Lon info
    if "lat" in da.coords and "lon" in da.coords:
        lat0, lat1 = float(da.lat.values[0]), float(da.lat.values[-1])
        lon0, lon1 = float(da.lon.values[0]), float(da.lon.values[-1])
        html += f"<p><strong>Lat:</strong> {lat0:.2f} → {lat1:.2f} | <strong>Lon:</strong> {lon0:.2f} → {lon1:.2f}</p>"

    # Visuals
    html += "<h3>Visualizations</h3>"
    try:
        if "time" in da.dims and da.sizes.get("time", 0) > 0:
            first = da.isel(time=0)
            last = da.isel(time=-1)
            img_first = _png_from_da(first, title=f"{var} @ t0")
            img_last  = _png_from_da(last,  title=f"{var} @ t{da.sizes['time']-1}")
            html += f'<h4>Initial</h4><img src="{img_first}" style="max-width:100%;border-radius:8px"/>'
            if da.sizes["time"] > 1:
                html += f'<h4>Final</h4><img src="{img_last}" style="max-width:100%;border-radius:8px"/>'

            if "lat" in da.dims and "lon" in da.dims:
                lat_i = da.sizes["lat"] // 2
                lon_i = da.sizes["lon"] // 2
                series = da.isel(lat=lat_i, lon=lon_i)
                fig, ax = plt.subplots(figsize=(10,4))
                series.plot(ax=ax)
                ax.set_title(f"{var} time series @ center")
                ax.set_xlabel("time")
                ax.set_ylabel(var)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight")
                plt.close(fig)
                img_series = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
                html += f'<h4>Center Time Series</h4><img src="{img_series}" style="max-width:100%;border-radius:8px"/>'
        else:
            img = _png_from_da(da, title=f"{var} snapshot")
            html += f'<img src="{img}" style="max-width:100%;border-radius:8px"/>'
    except Exception as e:
        html += f"<p><strong>Plot error:</strong> {e}</p>"

    # Stats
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
        html += f"<p><strong>Stats error:</strong> {e}</p>"

    await flyte.report.replace.aio(html)
    await flyte.report.flush.aio()
    return "ok"


@forecast_env.task
async def ingest_and_forecast(start_date: str, end_date: str, ic_dir: str, output_dir: str) -> Dir:
    # Use dirs for local storage
    os.makedirs(ic_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    ic_data = await ingest(start_date, end_date, ic_dir)
    forecast_data = await forecast(start_date, end_date, ic_data, output_dir)

    await forecast_snapshot(forecast_data, "temperature")

    return forecast_data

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