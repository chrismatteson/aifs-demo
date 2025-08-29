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
# ]
# ///

import datetime
import os
from typing import List
import asyncio

import flyte
from flyte.io import Dir, File
import pandas as pd

import zarr
from zarr.storage import LocalStore
from tqdm import tqdm
import numpy as np
import earthkit.data as ekd
import earthkit.regrid as ekr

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

env = flyte.TaskEnvironment(
    name="aifs",
    resources=flyte.Resources(cpu="4",memory="1000Mi"),
    image=flyte.Image.from_uv_script(__file__, name="aifs", pre=True),
)


@env.task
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
    print(dates)

    #for date in tqdm(dates, desc="processing dates"):
    #    get_and_store_date_local(date, store)
    results = []
    async for result in flyte.map.aio(get_and_store_date_local, dates, output_dir):
        results.append(result)
    
    print(f"Data stored in: {output_dir}")
    print(results)

    return await Dir.from_local(output_dir)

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

@env.task
async def get_and_store_date_local(date: datetime.datetime, output_dir: str) -> str:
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
    
    return group_name  # Just return the group name since data is already stored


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
@env.task
async def get_sfc_data(date: datetime.datetime) -> dict[str, np.ndarray]:
    data_dict = {}
    for param in PARAM_SFC:
        data_dict.update(get_data_for_date(date, param))
    return data_dict

@env.task
async def get_soil_data(date: datetime.datetime) -> dict[str, np.ndarray]:
    data_dict = {}
    for param in PARAM_SOIL:
        data_dict.update(get_data_for_date(date, param, SOIL_LEVELS))
    return data_dict

@env.task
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


if __name__ == "__main__":
    flyte.init()
    run = flyte.run(
        ingest,
        start_date="2025-01-01",
        end_date="2025-01-02",
        output_dir="./aifs-data/initial-conditions",
    )
    print(run.url)