import ast
import warnings
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Never, cast, overload
from urllib.parse import unquote

import dask.array
import numpy as np
import webob
import xarray as xr
import xarray.coding.common
import xarray.conventions
from pydap.handlers import lib
from pydap.handlers.lib import BaseHandler
from pydap.model import BaseType, DatasetType, GridType
from webob.dec import wsgify
from webob.exc import HTTPClientError, HTTPNotFound

from sigrid.harmonize import Coords
from sigrid.harmonize.catalog import Catalog

type WSGIApp = Callable[[dict, Callable], Iterable[bytes]]

class CatalogVariableHandler:
    """Uses a Catalog to find the variable corresponding to
    the request URL, and generates an OPeNDAP response for it.
    """

    def __init__(self, catalog: Catalog):
        self.catalog = catalog

    @wsgify
    def __call__(self, request: webob.Request) -> WSGIApp:
        url_path = request.path_info

        segments = [
            unquote(segment, errors='strict')
            for segment in url_path.rsplit('/')
        ]

        if any('/' in segment for segment in segments):
            raise HTTPClientError('Path segments may not contain encoded slash')

        parent_path = '/'.join(segments[:-1])

        last_segment = segments[-1]
        if not last_segment.endswith(('.das', '.dds', '.dods')):
            return HTTPNotFound()

        var_expr, _ = last_segment.rsplit('.', 1)

        if ':' in var_expr:
            var, expr = var_expr.split(':', 1)
        else:
            var = var_expr
            expr = None

        ds = self.catalog.open_variable(f'{parent_path}/{var}')

        if ds is None:
            return HTTPNotFound()

        if expr is not None:
            ds = eval_str(ds, expr)

        return XarrayHandler(var, ds)


class XarrayHandler(BaseHandler):
    """Translates an xarray Dataset to a pydap Dataset, and (by inheriting from
    BaseHandler) translates that pydap Dataset to an OPeNDAP response.
    """
    def __init__(self, name: str, xr_ds: xr.Dataset):
        BaseHandler.__init__(self)

        # Scalar coordinates break pydap. TODO fix pydap.
        xr_ds = xr_ds.drop_vars(
            [name for name, coord in xr_ds.coords.items() if coord.dims == ()]
        )

        # Attributes that contain quotes cause pydap to produce an invalid response.
        # TODO fix pydap, or at least figure out how to escape quotes before
        # passing them to pydap.
        xr_ds.attrs = {
            k: v
            for k, v in xr_ds.attrs.items()
            if not isinstance(v, str) or '"' not in v
        }

        # Try to read one element from the dataset. If we're going to fail,
        # it's better to fail here, before the response headers have been sent,
        # than to fail after sending a 200 response. Success here doesn't
        # guarantee success for the rest of the dataset, but it catches simple
        # configuration errors like misconfigured icechunk virtual chunk directory.
        # TODO maybe instead of doing an extra read here, we can find a way to defer
        # sending the headers until the first chunk has been read successfully?
        da = next(iter(xr_ds.data_vars.values()))
        da.isel({dim: 0 for dim in da.dims}).data  # noqa: B018

        # TODO populate last-modified
        # self.additional_headers.append(
        #     (
        #         "Last-modified",
        #         (
        #             formatdate(
        #                 time.mktime(time.localtime(os.stat(filepath)[ST_MTIME]))
        #             )
        #         ),
        #     )
        # )

        assert all(isinstance(d, str) for d in xr_ds.dims)
        dims = cast(Iterable[str], xr_ds.dims)

        vars, attrs = encode_cf(xr_ds)

        # Build dataset. BaseHandler.__call__ expects to find this on self.

        self.dataset = DatasetType(name, attributes=attrs)

        vdims = [dim for dim in dims if dim in vars]
        for dim in vdims:
            data = vars[dim].data
            attributes = vars[dim].attrs
            self.dataset[dim] = BaseType(str(dim), data, None, attributes)
            # TODO deal with the type error when I deal with groups and
            # understand what's intended.
            self.dataset[dim].dims = ["/" + str(dim)]  # pyright: ignore[reportAttributeAccessIssue]

        # add grids
        grid_names = [var for var in vars if var not in dims]
        for grid_name in grid_names:
            var = vars[grid_name]
            # make dimension a fully qualifying name
            dimensions = ["/" + str(dim) for dim in var.dims]
            data = var.data
            if isinstance(data, dask.array.Array):
                data = DaskArrayProxy(data)
            array = BaseType(
                str(grid_name),
                data,
                dims=dimensions,
                **var.attrs,
            )
            grid = GridType(str(grid_name), attributes=var.attrs)
            grid[str(grid_name)] = array
            for dim in var.dims:
                if dim in self.dataset:
                    grid[dim] = self.dataset[dim]
            self.dataset[grid_name] = grid

    def __call__(self, environ, start_response):
        req = webob.Request(environ)
        _, response_type = req.path.rsplit(".", 1)
        if response_type == "das":
            req.query_string = ""
        projection, selection = lib.parse_ce(req.query_string)
        buffer_size = environ.get("pydap.buffer_size", lib.BUFFER_SIZE)

        # build the dataset and pass it to the proper response, returning a
        # WSGI app
        dataset = self.parse(projection, selection, buffer_size)
        app = self.responses[response_type](dataset)
        app.close = self.close

        # now build a Response and set additional headers
        res = req.get_response(app)
        for key, value in self.additional_headers:
            res.headers.add(key, value)

        if self._gzip:
            res.encode_content()
        return res(environ, start_response)


class DaskArrayProxy:
    """Adds a tobytes method to dask Array so that pydap can serialize it"""
    def __init__(self, arr: dask.array.Array):
        self._arr = arr

    def __getattr__(self, name: str):
        return getattr(self._arr, name)

    def __getitem__(self, index):
        return self.__class__(self._arr[index])

    def astype(self, t):
        return self.__class__(self._arr.astype(t))

    def view(self, x):
        return self.__class__(self._arr.view(x)) # pyright: ignore[reportAttributeAccessIssue] Missing from type defs?

    def tobytes(self):
        arr = self._arr.compute()
        bytes = arr.tobytes()
        return bytes


def encode_cf(ds: xr.Dataset) -> tuple[Mapping[str, xr.Variable], Mapping[str, str]]:
    """Convert our internal representation to CF standard metadata"""

    if Coords.target_end in ds.coords:
        if Coords.target not in ds.coords:
            raise ValueError(f"Dataset has {Coords.target_end} but not {Coords.target}")

        # Move target_end from coordinate to data variable, otherwise target_and
        # target_bnds get target_end as a coord, and it finds its way back into
        # the Dataset after we drop it.
        ds = ds.reset_coords(Coords.target_end)
        target_end = ds[Coords.target_end]
        ds = ds.drop_vars('target_end')
        target_bnds = xr.concat([ds[Coords.target], target_end], dim='nbound').transpose(..., 'nbound')
        ds = ds.assign_coords(target_bnds=target_bnds)
        ds['target'].attrs['bounds'] = 'target_bnds'

    # Populate data variables' "coordinates" attribute, to indicate that
    # e.g. target and target_bounds are auxiliary coordinates rather than
    # sibling data variables.
    for da in ds.data_vars.values():
        aux_coords = set(da.attrs.get('coordinates', '').split())
        if Coords.S in da.dims:
            aux_coords |= {Coords.target, 'target_bnds'}
        if aux_coords:
            da.attrs['coordinates'] = ' '.join(aux_coords)

    # Check for NaNs in floats that will be converted to ints
    for cname, coord in ds.coords.items():
        if (
            np.issubdtype(coord.dtype, np.floating) and
            np.issubdtype(coord.encoding.get('dtype'), np.integer) and
            '_FillValue' not in coord.encoding and
            coord.isnull().any()
        ):
            raise Exception(f"Coordinate {cname} can't be encoded as {coord.encoding['dtype']} because it contains NaNs.")

    # Apply xarray's cf-encoding. Now we know there are no NaNs in floats being
    # converted to ints, so we can suppress xarray's warning about that.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', '.* floating point data as an integer dtype without any _FillValue .*', xarray.coding.common.SerializationWarning)
        vars, attrs = cast(
            tuple[Mapping[str, xr.Variable], Mapping[str, str]],
            xarray.conventions.cf_encoder(ds.variables, ds.attrs)
        )

    return vars, attrs


def eval_str(ds: xr.Dataset, expr: str) -> xr.Dataset:
    root = ast.parse(expr, mode='eval')
    node = root.body

    if not isinstance(node, (ast.Name, ast.Call)):
        raise SyntaxError("Top level expression must return a Grid.")  # noqa: TRY004

    result_da = eval_node(ds, node)
    result_ds = result_da.to_dataset()
    return result_ds


Constant = str | bool | int | float | None

@overload
def eval_node(ds: xr.Dataset, node: ast.Constant) -> Constant:
    ...

@overload
def eval_node(ds: xr.Dataset, node: ast.Name | ast.Call) -> xr.DataArray:
    ...

@overload
def eval_node(ds: xr.Dataset, node: ast.expr) -> Constant | xr.DataArray:
    ...

def eval_node(ds, node):
    if isinstance(node, ast.Name):
        return ds[node.id]
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (str, bool, int, float, type(None))):
            raise SyntaxError(f"Constant of illegal type: {node.value}")  # noqa: TRY004
        return node.value
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            return functions[node.func.id](*(eval_node(ds, x) for x in node.args))
        raise SyntaxError(f"Illegal function {node.func}")
    raise SyntaxError(f'Unknown node type {node}')


def mean(da: xr.DataArray, coord: xr.DataArray) -> xr.DataArray:
    # TODO handle NaNs
    assert isinstance(coord.name, str)
    return da.mean(coord.name)


def season_mean(da: xr.DataArray, length: int) -> xr.DataArray:
    if Coords.S in da.coords:
        result = season_mean_forecast(da, length)
    elif Coords.T in da.coords:
        result = season_mean_obs(da, length)
    else:
        raise ValueError("Can't find a time dimension to delimit seasons")
    return result

def season_mean_forecast(da: xr.DataArray, length: int) -> xr.DataArray:
    # TODO handle daily
    month_length = (
        da['target_end'] - da['target']
    ).astype('timedelta64[s]').astype(int)
    sums = xr.Dataset({
        'weighted': da * month_length,
        'month_length': month_length
    }).rolling({Coords.L: length}).sum(Coords.L)

    # L and target now point to the start of the last month of the season. Shift
    # them back length - 1 months so they point at the start of the season.
    sums = sums.assign_coords({
        Coords.L: xr.Variable(
            dims=Coords.L,
            data=sums[Coords.L].values - (length - 1),
            attrs=sums[Coords.L].attrs,
            encoding=sums[Coords.L].encoding,
        ),
        Coords.target: xr.Variable(
            dims=(Coords.S, Coords.L),
            data=sums[Coords.target].values.astype('datetime64[M]') - np.timedelta64(length - 1, 'M'),
            attrs=sums[Coords.target].attrs,
            encoding=sums[Coords.target].encoding,
        ),
    })

    if Coords.target_end in sums.coords:
        sums = sums.assign_coords({
            Coords.target_end: xr.Variable(
                dims=(Coords.S, Coords.L),
                data=sums[Coords.target].values.astype('datetime64[M]') + np.timedelta64(length, 'M'),
                attrs=sums[Coords.target_end].attrs,
                encoding=sums[Coords.target_end].encoding,
            ),
        })

    # cut off the initial incomplete seasons
    sums = sums.isel({Coords.L: slice(length - 1, None)})
    result = sums['weighted'] / sums['month_length']
    result.name = da.name
    return result

def season_mean_obs(da: xr.DataArray, length: int) -> xr.DataArray:
    raise NotImplementedError()  # TODO

functions: Mapping[str, Callable[..., xr.DataArray]] = {
    'mean': mean,
    'season_mean': season_mean,
}
