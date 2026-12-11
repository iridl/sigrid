import logging
import os
import time

import werkzeug

import sigrid.serve.app

logger = logging.getLogger("werkzeug")


from werkzeug.serving import WSGIRequestHandler
from werkzeug.urls import uri_to_iri


class TimedRequestHandler(WSGIRequestHandler):
    def log_request(self, code="-", size="-"):
        # Stash code and size when Werkzeug calls log_request early,
        # instead of logging immediately.
        self._logged_code = code
        self._logged_size = size

    def run_wsgi(self):
        start_time = time.perf_counter()
        self._logged_code = "-"
        self._logged_size = "-"
        try:
            super().run_wsgi()
        finally:
            duration_ms = (time.perf_counter() - start_time) * 1000
            try:
                path = uri_to_iri(self.path)
                msg = f"{self.command} {path} {self.request_version}"
            except AttributeError:
                msg = self.requestline

            self.log(
                "info",
                f'"{msg}" {self._logged_code} {self._logged_size} ({duration_ms:.2f} ms)',
            )

if __name__ == "__main__":
    logger = logging.getLogger("werkzeug")
    logger.setLevel(logging.DEBUG)
    werkzeug.serving.run_simple(
        "localhost",
        int(os.environ['PYDAP_PORT']),
        sigrid.serve.app.app,
        request_handler=TimedRequestHandler,
        #use_reloader=True,
        #passthrough_errors=True,
    )
