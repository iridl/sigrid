import numpy as np
import pandas as pd
import xarray as xr
from numpy.testing import assert_allclose, assert_equal

from sigrid import harmonize
from sigrid.serve import opendap


def make_ds():
    ds = xr.Dataset(
        coords = {
            "S": pd.date_range(start='2020-01-01', periods=24, freq='MS'),
            "L": np.arange(3),
            "M": np.arange(1, 6),  # Ensemble members 1..5
            "Y": np.arange(-90, 91, 10),
            "X": np.arange(0, 360, 10),
        }
    )
    ds = harmonize.add_target(ds, 'M')

    # A version of S that's in months since the first value
    S_months = ds['S'].values.astype('datetime64[M]').astype(int)
    S_contribution = S_months - S_months[0]
    S = xr.DataArray(data=S_contribution, coords={'S': ds['S']})

    # Construct the data variable as the sum of all the coordinate values at
    # each point.
    ds['pr'] = S + ds['L'] + ds['M'] + ds['Y'] + ds['X']

    return ds


def test_mean():
    ds_in = make_ds()
    ds_out = opendap.eval_str(ds_in, "mean(pr, M)")
    assert isinstance(ds_out, xr.Dataset)
    assert 'pr' in ds_out.data_vars
    assert tuple(ds_out['pr'].dims) == ('S', 'L', 'Y', 'X')
    for c in ds_out.coords:
        assert ds_out[c].equals(ds_in[c])
    assert_equal(
        ds_in['pr'].sel(S='2020-01-01', L=0, Y=-90, X=0).values,
        [-89, -88, -87, -86, -85]
    )
    assert_equal(
        ds_out['pr'].sel(S='2020-01-01', L=0, Y=-90, X=0).values,
        -87
    )


def test_season_mean():
    ds_in = make_ds()
    ds_out = opendap.eval_str(ds_in, "season_mean(pr,2)")
    assert isinstance(ds_out, xr.Dataset)
    assert 'pr' in ds_out.data_vars

    # Verify the inputs to the weighted average
    assert_equal(
        ds_in['pr'].sel(S='2020-01-01', L=slice(1,2), M=1, Y=-90, X=0).values,
        [-88, -87]
    )
    # Now verify the result of the weighted average
    assert_allclose(
        ds_out['pr'].sel(S='2020-01-01', L=1, M=1, Y=-90, X=0).values,
        (-88 * 29 + -87 * 31) / (29 + 31)
    )

    assert_equal(
        ds_out['target'].sel(S='2020-01-01').values,
        np.array(['2020-01-01', '2020-02-01'], dtype='datetime64')
    )
    assert_equal(
        ds_out['target_end'].sel(S='2020-01-01').values,
        np.array(['2020-03-01', '2020-04-01'], dtype='datetime64')
    )
