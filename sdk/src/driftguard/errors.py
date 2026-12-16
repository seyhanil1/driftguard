class DriftGuardError(Exception):
    """Base class. Raised only by *explicit* calls (upload_reference, get_drift, ...);
    the logging path (``log_prediction`` / ``track_prediction``) never raises."""


class DriftGuardConnectionError(DriftGuardError):
    """The server could not be reached (network error, timeout)."""


class DriftGuardAPIError(DriftGuardError):
    """The server answered with a non-2xx status."""

    def __init__(self, status_code: int, detail: object) -> None:
        super().__init__(f"HTTP {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail
