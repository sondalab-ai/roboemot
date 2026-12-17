import logging

import uvicorn

from .app import create_app
from .config import Settings
from . import tls


def main():
    settings = Settings()
    settings.check()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # An open dashboard asks for the status every few seconds, which would bury everything else.
    logging.getLogger("uvicorn.access").addFilter(lambda record: "/v1/status" not in record.getMessage())
    secure = {}
    if settings.https:
        cert, key = (settings.tls_cert, settings.tls_key) if settings.tls_cert else tls.ensure(settings.tls_folder, settings.host)
        logging.getLogger(__name__).info("HTTPS with %s, SHA-256 %s", cert, tls.fingerprint(cert))
        secure = {"ssl_certfile": cert, "ssl_keyfile": key}
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, **secure)


if __name__ == "__main__":
    main()
