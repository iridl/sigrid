import numpy as np
import pytest
import xarray as xr

from sigrid import preprocess


def make_opener(coords, drop_coords=('time',)):
    return preprocess._FileOpener(
        original_time_dim=None,
        open_kwargs={},
        data_vars=None,
        drop_coords=list(drop_coords),
        expand_coords=[],
        aux_coords=[],
        coords=coords,
    )


def write_file(tmp_path, n_records):
    data = np.arange(n_records * 2 * 3, dtype=np.float32).reshape(n_records, 2, 3)
    path = tmp_path / 'f.nc'
    xr.Dataset(
        {'x': (('time', 'lat', 'lon'), data)},
        coords={'time': np.arange(n_records), 'lat': [0.0, 1.0], 'lon': [0.0, 1.0, 2.0]},
    ).to_netcdf(path)
    return path, data


def write_level_file(tmp_path, levels):
    data = np.arange(len(levels) * 2, dtype=np.float32).reshape(len(levels), 2)
    path = tmp_path / 'p.nc'
    xr.Dataset(
        {'x': (('P', 'lat'), data)},
        coords={'P': levels, 'lat': [0.0, 1.0]},
    ).to_netcdf(path)
    return path, data


COORDS = preprocess.FileCoords(np.datetime64('2026-10-03T00:00'), None, None, None)


@pytest.mark.parametrize('n_records', [62, 91, 92])
def test_records_padded_by_position(tmp_path, n_records):
    # GEOS-S2S-3 forecast: `time` (lead records) is dropped, so records are
    # matched by position and shorter files are NaN-padded to 92.
    path, data = write_file(tmp_path, n_records)
    with make_opener({'time': np.arange(92)}).open(path, COORDS) as ds:
        x = ds['x'].isel(IRIDL_time=0)
        assert x.sizes['time'] == 92
        assert x.dtype == np.float32
        np.testing.assert_array_equal(x['time'].values, np.arange(92))
        np.testing.assert_array_equal(x.isel(time=slice(0, n_records)).values, data)
        assert x.isel(time=slice(n_records, None)).isnull().all()


def test_too_many_records_raises(tmp_path):
    path, _ = write_file(tmp_path, 93)
    with pytest.raises(Exception, match='93 records, more than the 92 expected'):
        make_opener({'time': np.arange(92)}).open(path, COORDS)


@pytest.mark.parametrize('n_days', [28, 30, 31])
def test_climatology_months(tmp_path, n_days):
    # hindcast-climatology: months of 28..31 days padded to 31.
    path, data = write_file(tmp_path, n_days)
    with make_opener({'time': np.arange(31)}).open(path, COORDS) as ds:
        x = ds['x'].isel(IRIDL_time=0)
        assert x.sizes['time'] == 31
        np.testing.assert_array_equal(x.isel(time=slice(0, n_days)).values, data)
        assert x.isel(time=slice(n_days, None)).isnull().all()


@pytest.mark.parametrize('levels, expected', [
    ([500], [np.nan, 0, np.nan]),
    ([800, 500], [np.nan, 1, 0]),
    ([200, 500, 800], [0, 1, 2]),
])
def test_labels_aligned(tmp_path, levels, expected):
    # A dim with a coordinate is aligned by its values, not position.
    path, data = write_level_file(tmp_path, levels)
    with make_opener({'P': [200, 500, 800]}, drop_coords=()).open(path, COORDS) as ds:
        x = ds['x'].isel(IRIDL_time=0)
        np.testing.assert_array_equal(x['P'].values, [200, 500, 800])
        rows = [data[i] if not np.isnan(i) else [np.nan, np.nan] for i in expected]
        np.testing.assert_array_equal(x.values, np.array(rows, dtype=np.float32))


def test_unexpected_label_raises(tmp_path):
    path, _ = write_level_file(tmp_path, [500, 1000])
    with pytest.raises(Exception, match='not among the expected'):
        make_opener({'P': [200, 500, 800]}, drop_coords=()).open(path, COORDS)


def test_missing_dim_skipped(tmp_path):
    # Not every variable has every dim, so a dim the file lacks is ignored.
    path, data = write_file(tmp_path, 64)
    with make_opener({'nope': np.arange(3)}).open(path, COORDS) as ds:
        x = ds['x'].isel(IRIDL_time=0)
        assert 'nope' not in x.dims
        np.testing.assert_array_equal(x.values, data)


def test_unset_changes_nothing(tmp_path):
    # Regression: without the option the length is left as in the file.
    path, data = write_file(tmp_path, 64)
    with make_opener({}).open(path, COORDS) as ds:
        x = ds['x'].isel(IRIDL_time=0)
        assert x.sizes['time'] == 64
        np.testing.assert_array_equal(x.values, data)


def test_coords_through_descriptor(tmp_path):
    # Covers the constructor wiring, which _FileOpener tests don't.
    path, _ = write_file(tmp_path, 64)
    descriptor = preprocess.FileSetDescriptor(
        name='x',
        dir=tmp_path,
        catalog_path=preprocess.URLPath('x'),
        pattern=r'f\.nc$',
        drop_coords=['time'],
        coords={'time': np.arange(92)},
    )
    with descriptor.opener.open(path, COORDS) as ds:
        assert ds['x'].isel(IRIDL_time=0).sizes['time'] == 92


@pytest.mark.parametrize('old_name', ['pad_dims', 'dim_lengths'])
def test_old_names_are_rejected(tmp_path, old_name):
    # Catalogs still using an earlier name must fail loudly, not be ignored.
    with pytest.raises(TypeError):
        preprocess.FileSetDescriptor(
            name='x',
            dir=tmp_path,
            catalog_path=preprocess.URLPath('x'),
            pattern=r'f\.nc$',
            **{old_name: {'time': 91}}, # pyright: ignore[reportArgumentType]
        )
