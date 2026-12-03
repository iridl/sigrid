import os
from pathlib import Path

import dask.config
import icechunk

import sigrid.harmonize.catalog
import sigrid.serve

icechunk.initialize_logs()
# This application only reads, never writes, so this warning
# is unnecessary.
icechunk.set_logs_filter('[{message="The LocalFileSystem storage is not safe for concurrent commits}]=off')

# We get parallelism from concurrent requests. No parallelism within each
# request. If we do eventually want some parallelism, we'll have to balance
# the amount of dask parallelism with the number of gunicorn workers.
dask.config.set(scheduler="synchronous")

catalog_root = Path(os.environ['COOKED_CATALOG_ROOT'])
catalog = sigrid.harmonize.catalog.IndexPyCatalog(catalog_root)
app = sigrid.serve.Server(catalog)
