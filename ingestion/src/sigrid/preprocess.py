import argparse
import concurrent.futures
import copy
import enum
import fcntl
import importlib.util
import itertools
import os
import re
import traceback
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from concurrent.futures import Executor, Future
from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from types import TracebackType
from typing import Any, NamedTuple, Self, TypeVar, cast

import icechunk
import icechunk.session
import numpy as np
import tqdm
import xarray as xr
import xarray.conventions
import zarr
from zarr.errors import GroupNotFoundError

ALLOWED_ERROR_RATE = .1
PROGRESS_PERIOD = 1  # How often to print a progress update, in seconds

type Pathy = str | os.PathLike[str]

class TopConfig:
    def __init__(
            self,
            orig_root: Pathy,
            icechunk_root: Pathy,
            raw_catalog_root: Pathy,
    ) -> None:
        self.orig_root = Path(orig_root)
        self.icechunk_root = Path(icechunk_root)
        self.raw_catalog_root = Path(raw_catalog_root)

def config_from_env() -> TopConfig:
    config = TopConfig(
        os.environ['ORIG_DATA_ROOT'],
        os.environ['ICECHUNK_ROOT'],
        os.environ['RAW_CATALOG_ROOT']
    )
    return  config

class FileType(enum.StrEnum):
    nc3 = enum.auto()
    nc4 = enum.auto()

class URLPath:
    path: str
    def __init__(self, arg: "URLPath | str") -> None:
        if isinstance(arg, URLPath):
            self.path = arg.path
        else:
            self.path = arg.rstrip('/')

    @property
    def is_absolute(self) -> bool:
        return self.path.startswith('/')

    def __truediv__(self, arg: "URLPath | str") -> "URLPath":
        if isinstance(arg, URLPath):
            suffix = arg.path
        else:
            suffix = arg
        if suffix.startswith('/'):
            raise URLPathException("Can't append an absolute URLPath")
        return URLPath(f'{self.path}/{suffix}')

    def __str__(self) -> str:
        return self.path

class URLPathException(Exception):
    pass

@dataclass
class IcechunkInfo:
    relpath: str

@dataclass
class FileSetCatalog:
    _raw_catalog_root: Path
    _data_root: Path

    def get_entry(self, path_arg: str | URLPath) -> tuple["FileSetDescriptor", IcechunkInfo]:
        path_str = str(path_arg)
        dir, var_name = path_str.rsplit('/', maxsplit=1)
        index_path = self._raw_catalog_root / dir / 'index.py'
        defaults, vars = self._load_index(index_path)
        var_dict = defaults | vars[var_name]
        kwargs = dict(
            var_dict,
            dir=self._data_root / var_dict['dir'],
            name=var_name,
            catalog_path = URLPath(path_str)
        )
        return FileSetDescriptor(**kwargs), IcechunkInfo(path_str)

    def _load_index(self, index_path: Path):
        spec = importlib.util.spec_from_file_location('catalog', index_path)
        assert spec
        assert spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        defaults = dict(module.dataset)
        vars = defaults.pop('vars')
        return defaults, vars

    def list(self, dir=''):
        dir_path = self._raw_catalog_root / dir
        for index_path in dir_path.rglob('index.py'):
            rel_path = index_path.parent.relative_to(self._raw_catalog_root)
            _, vars = self._load_index(index_path)
            for var_name in vars:
                path_str = str(rel_path / var_name)
                yield path_str


class FileCoords(NamedTuple):
    t: np.datetime64
    m: int | None
    p: int | None
    l: int | None


class DatasetCoords(NamedTuple):
    # T is Iterable, not Sequence, to leave open the possibility of not
    # enumerating all the T values at once, which might involve listing
    # millions of files.
    T: Iterable[np.datetime64]
    M: Sequence[int] | None
    P: Sequence[int] | None
    L: Sequence[int] | None

T = TypeVar('T')

ABBREV_MONTH = ['', 'jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']

class FileSetDescriptor:
    """Instructions for combining a set of files into a higher-dimension array"""
    def __init__(
            self,
            *,
            name: str,
            dir: Path,
            catalog_path: URLPath,
            pattern: str,
            original_time_dim: str | None = None,
            open_kwargs: dict[str, Any] | None = None,
            backend_kwargs: dict[str, Any] | None = None,
            data_vars: str | Sequence[str] | None = None,
            drop_coords: str | Sequence[str] = (),
            expand_coords: str | Sequence[str] = (),
            aux_coords: str | Sequence[str] = (),
            coords: Mapping[str, Collection] | None = None,
            parse_match : Callable[[dict[str, str]],FileCoords] | None = None,
            drop_vars: str | Sequence[str] = (),  # TODO for backwards compatibility, remove when no longer needed
            # coordinate values, e.g. {'time': np.arange(92)} or
            # {'P': [200, 500, 800]}. (In these files `time` is the lead
            # dimension, the L of IRIDL.) Missing values are NaN-filled in
            # their position; unexpected extra values raise an error.
    ) -> None:
        # TODO constructor args need to be validated
        self.name = name
        self.dir = dir
        self.catalog_path = catalog_path
        self._matcher = re.compile(pattern)
        self.parse_match = parse_match or default_parse_match

        if drop_coords == ():
            drop_coords = drop_vars

        def ensure_list(x):
            if isinstance(x, str):
                return [x]
            return x

        if (
            backend_kwargs is not None and
            open_kwargs is not None and
            'backend_kwargs' in open_kwargs
        ):
            raise Exception("Use backend_kwargs or open_kwargs['backend_kwargs'] but not both")
        merged_open_kwargs = copy.deepcopy(open_kwargs or {})
        if backend_kwargs is not None:
            merged_open_kwargs['backend_kwargs'] = copy.deepcopy(backend_kwargs)
        self.opener = _FileOpener(
            original_time_dim,
            merged_open_kwargs,
            ensure_list(data_vars),
            ensure_list(drop_coords),
            ensure_list(expand_coords),
            ensure_list(aux_coords),
            copy.deepcopy(coords or {}),
        )

    def parse_path(self, path: str | Path) -> FileCoords | None:
        match = self._matcher.search(str(path))
        if not match:
            return None
        return self.parse_match(match.groupdict())

    @property
    def time_res(self):
        if 'hour' in self._matcher.groupindex:
            return 'hours'
        return 'days'


@dataclass
class _FileOpener:
    original_time_dim: str | None
    open_kwargs: dict[str, Any]
    data_vars: Sequence[str] | None
    drop_coords: Sequence[str]
    expand_coords: Sequence[str]
    aux_coords: Sequence[str]
    coords: Mapping[str, Sequence[Any]]

    def open(self, path: Path, file_coords: FileCoords) -> xr.Dataset:
        """Use as a context manager or call close() on the dataset when finished with it."""
        # decode_coords doesn't control decoding of coordinate values, it controls
        # which variables become coordinates as opposed to data variables. That's
        # important because expand_dims affects data vars only.
        #
        # rioxarray only accepts decode_coords='all'. Initially 'all' sounded like
        # the behavior we wanted for all file types (automatically interpret bounds
        # variables as coords instead of data vars), but as of xarray 2026.2.0 it's
        # badly implemented: it removes the `bounds` attribute, so the relationship
        # between the main coordinate and its bounds coordinate is lost. So now for
        # every file type except .tif, we use decode_coords=True, and if bounds
        # variables are present, we use the explicit aux_coords option in the raw
        # catalog to indicate that they should be turned into coordinates. If we
        # ever get a .tif file with a bounds variable in it, we're in trouble.
        if path.suffix == '.tif':
            decode_coords = 'all'
        else:
            decode_coords = True

        effective_open_kwargs = copy.deepcopy(self.open_kwargs)
        # Default: don't persist cfgrib's .idx cache files to disk. Any explicit
        # 'indexpath' in the catalog's backend_kwargs overrides this default.
        if path.suffix in ('.grb', '.grib'):
            effective_open_kwargs.setdefault('backend_kwargs', {}).setdefault('indexpath', '')
        try:
            ds_orig = xr.open_dataset(
                path,
                # Pass CF attributes through to icechunk unchanged.
                mask_and_scale=False,
                decode_times=False,
                decode_coords=decode_coords,
                **effective_open_kwargs
            )
        except Exception as e:
            e.add_note(f'While attempting to open {path}')
            raise

        ds = ds_orig

        if self.data_vars is not None:
            # cast works around a bug in xarray's type hints: when x is a
            # sequence, ds[x] is a Dataset, not a DataArray.
            ds = cast(xr.Dataset, ds[self.data_vars])

        if self.drop_coords is not None:
            # TODO I want this to affect only coords, but SPEAR is currently
            # using it to drop TIME_bnds, which is a variable. Coordinate
            # the catalog fix with Azhar, then uncomment this check.
            # if not all(c in ds.coords for c in self.drop_coords):
            #     raise Exception(
            #         f"Not all of {self.drop_coords} are present as coordinates."
            #     )
            ds = ds.drop_vars(self.drop_coords)

        # Give dims whose extent varies from file to file a fixed set of
        # coordinate values. Values the file lacks are NaN-filled in their
        # position (a file with only 500 hPa becomes [NaN, 500, NaN] for
        # [200, 500, 800]); values beyond the expected ones raise an error.
        # If the dim has no coordinate (e.g. lead records; the catalog drops
        # it via drop_vars), the records are taken to be the first ones of
        # `expected`: shorter files are padded with NaN at the end, and the
        # dim gets `expected` as its coordinate.
        # A dim the file lacks is skipped: not every variable has every dim.
        for dim, expected in self.coords.items():
            if dim not in ds.dims:
                continue
            expected = np.asarray(expected)
            if dim in ds.indexes:
                # Cases with coordinates are aligned by their corresponding labels (values).
                # Alignment is performed based on the expected values.
                #
                # For example, if the expected P values are P = [200, 500, 800],
                # a date with P = [500] will be aligned as [NaN, 500, NaN],
                # a date with P in a different order P = [800 500] will be aligned as [NaN, 500, 800],
                #
                # However, a date with P = [500, 1000] raises an exception,
                # since 1000 is not an expected value.
                extra = ds.indexes[dim].difference(list(expected))
                if len(extra):
                    raise Exception(
                        f'{path}: "{dim}" has values {list(extra)} that are '
                        f'not among the expected {list(expected)}'
                    )
                ds = ds.reindex({dim: expected})
            else:
                # This case applies when the coordinate is missing (e.g., when 'time' is
                # removed using drop_vars). In this scenario, data is aligned by position.
                #
                # For example, index.py provides a time coordinate of length 92:
                # 'coords': {'time': np.arange(92)}
                #
                # - A date with 62 records: 62 data points + 30 NaN values, time = [0..91].
                # - A date with 92 records: no padding required, time = [0..91].
                # - A date  >   92 records: raises an exception, since the number of
                #   records exceeds the expected time dimension.
                size = ds.sizes[dim]
                if size > len(expected):
                    raise Exception(
                        f'{path}: "{dim}" has {size} records, more than the '
                        f'{len(expected)} expected'
                    )
                ds = ds.pad({dim: (0, len(expected) - size)})
                ds = ds.assign_coords({dim: expected})

        # Data vars get expanded along IRIDL_time, coords don't unless they're
        # explicitly listed in expand_coords.
        # Note: this has no effect on which variables appear as coordinates
        # in the pydap response. That's controlled by the data vars' "coordinates"
        # attributes, which we set elsewhere.
        if self.aux_coords:
            ds = ds.set_coords(self.aux_coords)

        if file_coords.p is not None:
            ds = ds.expand_dims(P=[file_coords.p])
        if file_coords.m is not None:
            ds = ds.expand_dims(M=[file_coords.m])
        if file_coords.l is not None:
            ds = ds.expand_dims(L=[file_coords.l])

        t_dim = self.original_time_dim
        if t_dim is None:
            ds = expand(ds, 'IRIDL_time', self.expand_coords)
        else:
            if t_dim in ds.dims:
                for v in ds.data_vars.values():
                    if v.dims[0] != t_dim:
                        raise Exception(f'{t_dim} is not the outermost dimension')
            elif t_dim in ds.coords:
                # promote scalar coordinate to a dimension coordinate
                assert ds.coords[t_dim].shape == ()
                ds = expand(ds, t_dim, self.expand_coords)
            else:
                raise Exception(f'No dimension named "{t_dim}" is present')

            # It's conceivable that someone might put multiple starts in a file,
            # but I haven't encountered that yet.
            assert len(ds[t_dim]) == 1, "Don't know how to handle multiple initializations in a single file."

            # Rename the dimension, but not the existing coordinate variable.
            ds = ds.rename_dims({t_dim: 'IRIDL_time'})

        # Now the IRIDL_time dimension is guaranteed to exist. Give it a coordinate variable.
        ds = ds.assign_coords({'IRIDL_time': ('IRIDL_time', [file_coords.t])})

        # The presence of a scalar coordinate causes to_zarr with region= to fail
        # TODO scalar coordinates that vary from file to file should be converted
        # into array coordinates with the appropriate dimensions; scalar coordinates
        # that are constant across the datasets should become scalar coordinates on
        # the dataset.
        ds = ds.drop_vars([c for c in ds.coords if ds.coords[c].dims == ()])

        # Make sure there's only one index for the IRIDL_time dimension. Having multiple
        # indexes on the same dimension causes problems with region=
        ds = ds.drop_indexes(
            (
                name for name, coord in coords_of(ds).items()
                if 'IRIDL_time' in coord.dims and coord.name != 'IRIDL_time'
            ),
            errors='ignore',
        )

        # No GMAO, we're not going to waste our disk space and bandwidth
        # storing your forecasts to nine decimal digits of precision.
        # TODO this goes against our general policy of sticking as closely
        # as possible to the provider's representation. If most providers
        # provide 32-bit data, how much does it really harm us if one uses
        # 64 bits? Pydap responses should be 32-bit, but we could do the
        # rounding in pydap instead?
        # Caution: this causes the data variables to be loaded into memory.
        for varname in ds.data_vars:
            if ds[varname].dtype == np.dtype('float64'):
                ds[varname] = ds[varname].astype(np.float32)

        # Without this, there are errors at shutdown after processing TIFF
        # files, and we probably leak file descriptors for all file types.
        ds.set_close(ds_orig.close)

        return ds


class FileSetListing:
    def __init__(self, descriptor: FileSetDescriptor) -> None:
        # Scan all the file names to determine the T, M, and P coordinates.
        # TODO We only really need to do this the first time.
        # Once we've created the icechunk store, we can get the shape from
        # that, and only scan files that we actually need to read.
        self._path_strs: dict[FileCoords, str] = {}
        for path_str in walk_files(descriptor.dir):
            coords = descriptor.parse_path(path_str)
            if coords is not None:
                self._path_strs[coords] = path_str
        self.coords = assemble_coords(self._path_strs.keys())

    def list_times(self, first: np.datetime64 | None = None) -> Iterable[np.datetime64]:
        vals = self.coords.T
        if first is not None:
            vals = (v for v in vals if v >= first)
        return vals

    def get_path(self, coords: FileCoords) -> Path | None:
        path_str = self._path_strs.get(coords)
        if path_str is None:
            return None
        return Path(path_str)

def walk_files(root: Pathy) -> Iterator[str]:
    """Yield a Path for every regular file under root (recursively)."""
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                yield from walk_files(entry)
            elif entry.is_file(follow_symlinks=False):
                yield entry.path

def default_parse_match(values: dict[str, str]) -> FileCoords:
    t = m = p = l = None
    if 'year' in values or 'month' in values or 'day' in values or 'hour' in values:
        if not ('year' in values and 'month' in values):
            raise Exception('Path contains only a partial date')
        year = int(values['year'])
        try:
            month = int(values['month'])
        except ValueError:
            month = ABBREV_MONTH.index(values['month'].lower())
        if 'day' in values:
            day = int(values['day'])
        else:
            day = 1
        if 'hour' in values:
            hour = int(values['hour'])
        else:
            hour = 0
        t = np.datetime64(f'{year}-{month:02}-{day:02}T{hour:02}:00')
    else:
        raise Exception('No date was retrieved from path')
    if 'member' in values:
        m = int(values['member'])
    if 'pressure' in values:
        p = int(values['pressure'])
    return FileCoords(t, m, p, l)
    

def assemble_coords(coords: Iterable[FileCoords]) -> DatasetCoords:
    t_vals: set[np.datetime64] = set()
    m_vals: set[int | None] = set()
    p_vals: set[int | None] = set()
    l_vals: set[int | None] = set()
    for coord in coords:
        t_vals.add(coord.t)
        m_vals.add(coord.m)
        p_vals.add(coord.p)
        l_vals.add(coord.l)
    def helper[T: (int, str)](x: set[T | None], reverse: bool = False) -> list[T] | None:
        if None in x:
            assert x == {None}
            return None
        return sorted(cast(set[T], x), reverse=reverse)
    return DatasetCoords(
        sorted(t_vals), helper(m_vals), helper(p_vals, reverse=True), helper(l_vals)
    )

def expand(ds: xr.Dataset, dim: str, expand_coords: Iterable[str]) -> xr.Dataset:
    ds = ds.expand_dims(dim)
    for c in expand_coords:
        expanded = ds[c].expand_dims(dim)
        new_name = f'{c}_expanded'
        ds = ds.assign_coords({new_name: expanded})
        ds = ds.drop_vars(c)
        for other in coords_of(ds).values():
            if other.attrs.get('bounds') == c:
                other.attrs['bounds'] = new_name
    return ds

def update(
        top_config: TopConfig,
        descriptor: FileSetDescriptor,
        icechunk_info: IcechunkInfo,
        limit: int | None,
        first: np.datetime64 | None,
        parallel: int,
) -> bool:
    with open_icechunk_for_write(top_config, icechunk_info.relpath) as session:
        modified = update_session(
            session, descriptor, limit=limit, first=first, parallel=parallel
        )
        if modified:
            snapshot_id = session.commit(f'update from {descriptor.dir}')
            print(f'Committed snapshot: {snapshot_id}')
    return modified


@contextmanager
def open_icechunk_for_write(
        config: TopConfig,
        relpath: str,
        autocommit: bool = True,
) -> Generator[icechunk.Session, Any, None]:
    store_path = config.icechunk_root / relpath
    lock_path = store_path.with_name(f'{store_path.name}.lock')
    with lockfile(lock_path, wait=True):
        repo = get_repo(
            icechunk.local_filesystem_storage,
            store_path,
            config.orig_root
        )
        session = repo.writable_session('main')

        yield session

        if autocommit:
            if session.has_uncommitted_changes:
                snapshot_id = session.commit('autocommit')
                print(f'Committed snapshot: {snapshot_id}')
        else: # not autocommit
            if session.has_uncommitted_changes:
                print('Warning: discarding uncommitted changes')
                session.discard_changes()


@contextmanager
def lockfile(lock_path, wait=False) -> Generator[None, Any, None]:
    lock_path.parent.mkdir(exist_ok=True, parents=True)
    lock_file = lock_path.open(mode='a')
    nbflag = 0 if wait else fcntl.LOCK_NB
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | nbflag)

    yield

    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    lock_file.close()


def update_session(
        session: icechunk.session.Session,
        descriptor: FileSetDescriptor,
        *,
        limit: int | None,
        first: np.datetime64 | None,
        parallel: int
) -> bool:
    listing = FileSetListing(descriptor)
    try:
        existing = xr.open_zarr(session.store, zarr_format=3)
    # Icechunk store throws one error, Zarr store throws a different one.
    except (GroupNotFoundError, FileNotFoundError):
        # Exceptions thrown from inside an exception handler get confusing, so don't try creating the 
        # new store here.
        existing = None

    initialized = False
    if existing is None:
        initialize(session, descriptor.opener, descriptor.time_res, listing)
        initialized = True
        existing = xr.open_zarr(session.store, zarr_format=3)
        if limit is not None:
            limit -= 1  # We already wrote the first slice

    times_to_fetch = (
        t for t in listing.list_times(first=first)
        if t not in existing['IRIDL_time']
        # TODO if we have the T-slice but it's missing some P or M, fill in gaps?
    )
    times_to_fetch = list(itertools.islice(times_to_fetch, limit))

    if len(times_to_fetch) == 0:
        return initialized

    # Resize arrays to prepare them to receive the new chunks. Typically done
    # with xarray + dask, but I'm dropping down to zarr to avoid dask.
    # Any array that has the IRIDL_time dimension needs to be extended.
    zgroup = zarr.open_group(session.store, mode='r+', zarr_format=3)
    for name in existing.variables: # includes both coord and data vars
        assert isinstance(name, str)
        if 'IRIDL_time' in existing[name].dims:
            assert existing[name].dims[0] == 'IRIDL_time'
            z = zgroup[name]
            assert isinstance(z, zarr.Array)
            new_shape = ((z.shape[0] + len(times_to_fetch)),) + z.shape[1:]
            z.resize(new_shape)

    # Populate the time coordinate variable with the new values.
    # I tried to do this with xr.Dataset.to_zarr(append_dim=), but that wiped out the
    # zarr group's attributes.
    # TODO are you sure? There was a separate problem causing attributes not to be saved.
    # Possibly relevant: https://github.com/pydata/xarray/issues/8755
    new_times = xr.Variable('IRIDL_time', times_to_fetch, encoding=existing['IRIDL_time'].encoding)
    new_times_encoded = xarray.conventions.encode_cf_variable(new_times)
    z_arr = zgroup['IRIDL_time']
    assert isinstance(z_arr, zarr.Array)
    z_arr[-len(new_times_encoded):] = new_times_encoded.values

    # If any new time falls before/between existing ones, reorder.
    # At this point the arrays are laid out as [old..., new...] (unsorted).
    # Existing chunks are moved with icechunk's reindex_array (manifest-only);
    # the new slots stay empty and are filled later by write_one_file_slice.
    # NOTE: `existing` is still the view from BEFORE the resize, so
    # existing['IRIDL_time'] only have the old times.
    old_times = existing['IRIDL_time'].values
    new_times_ns = np.asarray(times_to_fetch)
    if len(old_times) > 0 and new_times_ns.min() < old_times.max():
        merged = np.union1d(old_times, new_times_ns)  # sorted, unique
        n_old = len(old_times)

        # No overlap between old and new times.
        # union1d drops duplicates, so if any time in times_to_fetch already
        # exists (or is repeated inside times_to_fetch), `merged` would be
        # shorter than the resized arrays (n_old + n_new). The computed
        # positions would then not match the array size and the final write
        # of the time coordinate would fail (or silently misplace data).
        assert len(merged) == n_old + len(new_times_ns), (
            f'times_to_fetch has duplicates or overlaps existing times: '
            f'expected {n_old + len(new_times_ns)} unique times, got {len(merged)}'
        )

        # The chosen approach is to use reindex_array, using a double index array, 
        #  forward and backward arrays, to ensure that the correct chunks are referenced 
        #  and that no indices end up pointing to chunks that have already been moved to a new position, 
        #  which could result in duplicate chunks which would be a mistake.
        #  https://icechunk.io/en/stable/guides/moving-chunks/#backward-function (see reindex_array section)

        # Using S as example (S2S ECMF reforecast v_2026 2006-2025): 
        #           old_times:  [2025-01-10, 2025-01-20, 2025-01-30], new_times = [2025-01-05, 2025-01-25]
        #           position:   [      0           1          2    ]              [      0          1   ]     
        #   merged  = [2025-01-05, 2025-01-10, 2025-01-20, 2025-01-25, 2025-01-30] (final sorted time axis)
        #  old_pos  = [                1           2                       4   ]  (final position of each old slice)
        old_pos = np.searchsorted(merged, old_times)  # new position of each existing slice
        #  fwd_map: old position -> new position   {0: 1, 1: 2, 2: 4}
        #   Tells icechunk where to move each existing chunk.
        fwd_map = {i: int(p) for i, p in enumerate(old_pos)} 
        # bwd_map: new position -> old position   {1: 0, 2: 1, 4: 2} 
        # It is the inverse of fwd_map. It allows reindex_array to clear positions 
        #  that should not receive any chunks, preventing stale data from remaining.
        bwd_map = {p: i for i, p in fwd_map.items()} 


        # The time axis is NOT assumed to be axis 0: each variable may have
        #  'IRIDL_time' in a different position, so the chunk-index remapping
        #  is built per variable for the axis `ax` where time lives.
        # Important Note: This is a way to make the implementation more general, but for now, 
        #                   it cannot be applied to other coordinates because reindex_array moves 
        #                   entire chunks. Therefore, it is only applicable to IRIDL_Time from the var, 
        #                   since its chunk size is 1, but not to coordinates such as Y, which has a chunk 
        #                   size of 121 
        #       (ECMF CY50):
        #                   variable              shape                     chunks (storage)      
        #                      tp             (1520, 47, 121, 240)          (1, 47, 121, 240)
        def make_forward(ax):
            def forward(idx):
                new = fwd_map.get(idx[ax])
                if new is None:
                    return None
                out = list(idx)
                out[ax] = new  # only the time component changes
                return out
            return forward

        def make_backward(ax):
            def backward(idx):
                # Positions that no existing chunk maps to (the new time slots)
                #  return None, so icechunk clears them instead of leaving stale data. 
                #  (more info on the S example above)
                old = bwd_map.get(idx[ax])
                if old is None:
                    return None
                out = list(idx)
                out[ax] = old
                return out
            return backward

        # Collect (name, array, time_axis) and validate ALL variables before
        #  touching anything, so a failed assertion cannot leave the session
        #  with some arrays already reindexed and others not.
        to_reorder = []
        for name in existing.variables:
            assert isinstance(name, str)
            if name == 'IRIDL_time' or 'IRIDL_time' not in existing[name].dims:
                continue

            ax = existing[name].dims.index('IRIDL_time')  # axis where time lives
            z = zgroup[name]
            assert isinstance(z, zarr.Array)

            if name in existing.data_vars:
                # One chunk per time step along the time axis => chunk index == time index ,
                #  which is what makes forward/backward valid. (see ECMF CY50 tp example above )
                assert z.chunks[ax] == 1, (
                    f'{name}: time chunk size must be 1 along axis {ax}, '
                    f'got chunks={z.chunks}'
                )

            to_reorder.append((name, z, ax))

        for name, z, ax in to_reorder:
            # reindex_array only moves whole chunks
            # Example:
            #               variable             shape                chunks (storage)
            #                  tp          (1520, 47, 121, 240)       (1, 47, 121, 240)
            if name in existing.data_vars:
                session.reindex_array(
                    f'/{name}',
                    forward=make_forward(ax),
                    backward=make_backward(ax),
                )
            else:
                # reindex_array only moves whole chunks and coordinates are a single chunk
                # along time, so we rewrite them in memory (cheap: they are small).
                # Example:
                #               variable             shape                chunks (storage)
                #           valid_time_expanded   (1660, 47)                (100000, 47)
                sl_old = [slice(None)] * z.ndim
                sl_old[ax] = slice(0, n_old)
                old_vals = z[tuple(sl_old)]

                fill = z.fill_value if z.fill_value is not None else 0
                new_vals = np.full(z.shape, fill, dtype=z.dtype)

                sl_new = [slice(None)] * z.ndim
                sl_new[ax] = old_pos  # old slices go to their sorted positions
                new_vals[tuple(sl_new)] = old_vals
                z[:] = new_vals

        # Sorted time coordinate (same encoding as the existing one)
        merged_encoded = xarray.conventions.encode_cf_variable(
            xr.Variable('IRIDL_time', merged, encoding=existing['IRIDL_time'].encoding)
        )
        z_arr[:] = merged_encoded.values

    # refresh our xarray view of the existing array to reflect the extended time coord
    existing = xr.open_zarr(session.store, zarr_format=3)

    # Write new values
    fork_session = session.fork()
    if parallel > 0:
        executor = concurrent.futures.ProcessPoolExecutor(max_workers=parallel)
    else:
        # We used to have --parallel=0 for debugging; but having multiple tasks
        # share the same ForkSession in the same process results in spurious
        # concurrent write errors, so this is currently disabled.
        # executor = SyncExecutor()
        raise Exception('--parallel 0 is currently broken')
    print('Starting writes')
    try:
        futures = [
            executor.submit(
                write_one_file_slice,
                fork_session,
                descriptor.opener,
                auto_detect_region(file_coords, existing),
                file_coords,
                path,
            )
            for t in times_to_fetch
            for m in listing.coords.M or [None]
            for p in listing.coords.P or [None]
            for l in listing.coords.L or [None]
            if (
                path := listing.get_path(file_coords := FileCoords(t, m, p, l))
            ) is not None
        ]
        total_count = len(futures)
        success_count = 0
        failure_count = 0
        not_done = futures
        modified_chunks = set()
        with tqdm.tqdm(total=total_count) as pbar:
            while not_done:
                done, not_done = concurrent.futures.wait(not_done, timeout=PROGRESS_PERIOD)
                for f in done:
                    if e := f.exception():
                        failure_count += 1
                        log_exception(e)
                    else:
                        success_count += 1
                        fork_session = f.result()
                        diff = fork_session.status()
                        assert not (diff.deleted_arrays or diff.deleted_groups or diff.new_arrays or diff.new_groups or diff.updated_arrays or diff.updated_groups)
                        for path, idxs in diff.updated_chunks.items():
                            for idx in idxs:
                                chunk = (path, tuple(idx))
                                if chunk in modified_chunks:
                                    raise Exception(f'Concurrent writes to the same chunk {chunk}')
                                modified_chunks.add(chunk)
                        session.merge(f.result())
                completed_count = success_count + failure_count
                pbar.update(len(done))
                if (
                    completed_count > 0 and
                    failure_count / completed_count > ALLOWED_ERROR_RATE
                ):
                    raise Exception('Too many failures')

    finally:
        executor.shutdown(cancel_futures=True, wait=False)
    return initialized or success_count > 0


class SyncExecutor(Executor):
    def submit[**P, T](
        self,
        fn: Callable[P, T],
        *args: P.args,
        **kwargs: P.kwargs
    ) -> Future[T]:
        future: Future[T] = Future()
        #print(fn, args, kwargs)
        # Executes immediately in the current thread
        result = fn(*args, **kwargs)
        future.set_result(result)
        return future

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None) -> None:
        self.shutdown()

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        pass


def write_one_file_slice(session: icechunk.session.ForkSession, opener: _FileOpener, region: Mapping[str, slice], file_coords: FileCoords, path: Path):
    try:
        with opener.open(path, file_coords) as ds:
            # Working around an xarray bug: when updating an existing zarr store, it
            # uses the _FillValue, scale_factor, and add_offset it finds in the
            # store, and doesn't tolerate the ds having one even if it's the same as
            # the one in the store. So we keep these attributes in initialize, which
            # creates the store, but drop them here when updating.
            for v in ds.variables:
                ds[v].attrs.pop('_FillValue', None)
                ds[v].attrs.pop('missing_value', None)
                ds[v].attrs.pop('scale_factor', None)
                ds[v].attrs.pop('add_offset', None)
            ds.to_zarr(session.store, region=region, zarr_format=3, consolidated=False)
    except Exception as e:
        e.add_note(f'On path {path}')
        raise
    return session


def initialize(
        session: icechunk.session.Session,
        opener: _FileOpener,
        time_res: str,
        listing: FileSetListing
) -> None:
    t = next(iter(listing.coords.T))
    file_coords = [
        [
            [
                FileCoords(t, m, p, l)
                for l in listing.coords.L or [None]
            ]
            for p in listing.coords.P or [None]
        ]
        for m in listing.coords.M or [None]
    ]
    file_slices_some_missing = [
        [
            [
                None if (path := listing.get_path(mpl_coords)) is None
                else opener.open(path, mpl_coords)
                for mpl_coords in mp_coords
            ]
            for mp_coords in m_coords
        ]
        for m_coords in file_coords
    ]
    example_ds = next(
        mpl_ds
        for m_slices in file_slices_some_missing
        for mp_slices in m_slices
        for mpl_ds in mp_slices
        if mpl_ds is not None
    )

    def empty_slice(c: FileCoords) -> xr.Dataset:
        result = xr.full_like(example_ds, np.nan)
        if c.m is not None:
            result['M'] = [c.m]
        if c.p is not None:
            result['P'] = [c.p]
        if c.l is not None:
            result['L'] = [c.l]
        return result

    # Replace missing files with an all-NaN slice.
    # TODO this isn't entirely desirable, because it means we can't detect
    # missing chunks in the initial slice just by reading zarr metadata, whereas
    # we can do that in other the other time slices. The alternatives are to use
    # to_zarr with compute=False (requires dask), or to drop down to the Zarr
    # API and create an xarray-compatible Zarr structure by hand.
    file_slices_all = [
        [
            [
                empty_slice(file_coords[i][j][k]) if ds is None else ds
                for k, ds in enumerate(mpl_slices)
            ]
            for j, mpl_slices in enumerate(mp_slices)
        ]
        for i, mp_slices in enumerate(file_slices_some_missing)
    ]


    # Combine a list of lists of (m, p, l) slices into a single t slice.
    # Note that we test for coord is None, not for len(slice) == 1,
    # because there are cases where we want to keep a dimension that has
    # length 1 (e.g. SubC GEFSv12 zg).
    if listing.coords.L is None:
        mp_slices = [
            [mp_slice[0] for mp_slice in p_slice]
            for p_slice in file_slices_all
        ]
    else:
        mp_slices = [
            [
                xr.concat(mp_slice, dim='L', coords='minimal')
                for mp_slice in p_slice
            ]
            for p_slice in file_slices_all
        ]
    if listing.coords.P is None:
        m_slices = [m_slice[0] for m_slice in mp_slices]
    else:
        m_slices = [
            xr.concat(m_slice, dim='P', coords='minimal')
            for m_slice in mp_slices
        ]
    if listing.coords.M is None:
        t_slice = m_slices[0]
    else:
        t_slice = xr.concat(m_slices, dim='M', coords='minimal')

    # Set chunking for data vars
    encoding: dict[str, dict[str, Any]] = {
        str(varname): {'chunks': tuple(da.sizes[dim] for dim in da.dims)}
        for varname, da in example_ds.data_vars.items()
    }

    # Work around xarray bug in coordination of missing_value and _FillValue.
    # See https://github.com/pydata/xarray/issues/7722
    for name, var_encoding in encoding.items():
        var = t_slice[name]
        missing = var.attrs.get('missing_value')
        if (
            isinstance(missing, Real)
            and '_FillValue' not in var.attrs
            and '_FillValue' not in var.encoding
        ):
            var_encoding['_FillValue'] = missing

    # Set chunking for coordinate vars. Force large chunks along the IRIDL_time
    # dimension, otherwise the length of the intial array (1) is used as the
    # chunk size, which makes reading the whole coord very expensive.
    encoding.update({
        str(coord_name): {
            'chunks': tuple(
                100_000 if dim == 'IRIDL_time' else coord.sizes[dim]
                for dim in coord.dims
            )
        }
        for coord_name, coord in t_slice.coords.items()
    })
    # Since we're only writing a single time slice, xarray doesn't have enough
    # information to choose the right temporal resolution. It defaults to
    # integer days, which doesn't work for a 6-hourly dataset like CFSv2.
    units = f'{time_res} since 1960-01-01'
    encoding['IRIDL_time'].update({'units': units, 'dtype': 'int32'})

    t_slice.to_zarr(session.store, consolidated=False, encoding=encoding)

    for m_slice in file_slices_some_missing:
        for mp_slice in m_slice:
            for ds in mp_slice:
                if ds is not None:
                    ds.close()


def get_repo(storage_factory: Callable[[str], icechunk.Storage], dir: Pathy, orig_root: Path | None = None) -> icechunk.Repository:
    storage = storage_factory(str(dir))
    if icechunk.Repository.exists(storage):
        repo = icechunk.Repository.open(storage)
    else:
        repo_config = icechunk.RepositoryConfig.default()
        print(f'Creating {dir}')
        repo = icechunk.Repository.create(
            storage,
            repo_config,
        )
        repo.save_config()

    return repo


def coords_of(ds: xr.Dataset | xr.DataArray):
    """A version of the coords attribute with a better type hint"""
    return cast(Mapping[str, xr.DataArray], ds.coords)


def raise_if_null(x: T | None, message: str) -> T:
    if x is None:
        raise Exception(message)
    return x


def auto_detect_region(slice_coords: FileCoords, dest: xr.Dataset):
    # Adapted from xarray's implementation of region='auto', but this is much faster
    # for the cases we encounter.
    externals = {
        'IRIDL_time': slice_coords.t,
        'M': slice_coords.m,
        'P': slice_coords.p,
        'L': slice_coords.l,
    }
    region: Mapping[str, slice] = {}
    for dim in dest.dims:
        # Xarray's type hints are inconsistent. Keys of Dataset.dims are Hashable,
        # but to_zarr(region=) only accepts str.
        assert isinstance(dim, str)
        val = externals.get(dim)
        if val is None:
            region[dim] = slice(None)
        else:
            index = dest.get_index(dim)
            idxs = index.get_indexer([val]) # type: ignore TODO

            if (idxs == -1).any():
                raise KeyError(
                    f"Not all values of coordinate '{dim}' in the new array were"
                    " found in the original store. Writing to a zarr region slice"
                    " requires that no dimensions or metadata are changed by the write."
                )

            if (np.diff(idxs) != 1).any():
                raise ValueError(
                    f"The auto-detected region of coordinate '{dim}' for writing new data"
                    " to the original store had non-contiguous indices. Writing to a zarr"
                    " region slice requires that the new data constitute a contiguous subset"
                    " of the original store."
                )
            region[dim] = slice(idxs[0], idxs[-1] + 1)
    return region


def open_icechunk(rel_path: str, decode_times: bool = True, decode_cf: bool = True):
    """Handy util for debugging in a REPL"""
    c = config_from_env()
    storage = icechunk.local_filesystem_storage(str(c.icechunk_root / rel_path))
    # Workaround for https://github.com/earth-mover/icechunk/issues/2105
    if not icechunk.Repository.exists(storage):
        raise Exception(f'No repository exists at {storage}')
    repo = icechunk.Repository.open(storage)
    session = repo.readonly_session("main")
    ds = xr.open_zarr(session.store, zarr_format=3, decode_times=decode_times, decode_cf=decode_cf)
    return ds

def summarize_result(x: bool | Exception) -> str:
    if x is True:
        message = 'Success, new data appended.'
    elif x is False:
        message = 'Success, no new data to append.'
    elif isinstance(x, Exception):
        message = f'{x.__class__.__name__}: {x}'
    return message

def log_exception(e: BaseException):
    traceback.print_exception(e)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vars", nargs="*")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--first", type=np.datetime64)
    parser.add_argument("--parallel", type=int, default=1)
    args = parser.parse_args()

    top_config = config_from_env()

    raw_cat = FileSetCatalog(
        top_config.raw_catalog_root,
        top_config.orig_root
    )
    vars_or_dirs = args.vars or ['']

    # I wish this worked as a context manager, so we could suppress the warning
    # only when the lock is held.
    icechunk.set_logs_filter('[{message="The LocalFileSystem storage is not safe for concurrent commits}]=off')

    results = {}
    for arg in vars_or_dirs:
        if arg.endswith('/'):
            vars = list(raw_cat.list(arg))
        else:
            vars = [arg]
        for var in vars:
            print(var)
            try:
                entry_info = raw_cat.get_entry(var)
                descriptor, icechunk_info = entry_info
                modified = update(
                    top_config, descriptor, icechunk_info,
                    args.limit, args.first, args.parallel
                )
                print(open_icechunk(var))
                results[var] = modified
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                results[var] = e

    print('\n\nSummary:')
    for k, v in results.items():
        print(f'{k}: {summarize_result(v)}')



if __name__ == '__main__':
    main()
