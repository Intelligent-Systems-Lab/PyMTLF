import argparse
import asyncio
import logging

import uvicorn

from py_mtlf.app import create_app, create_external_app
from py_mtlf.config import load_settings


async def serve(servers: list[uvicorn.Server]) -> None:
    # Each server chains the shutdown signal to the one started before it.
    await asyncio.gather(*(server.serve() for server in servers))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the internal MTLF backend")
    parser.add_argument("--config", default="config/local.yaml")
    args = parser.parse_args()

    settings = load_settings(args.config)
    logging.basicConfig(
        level=getattr(logging, settings.log.level),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    app = create_app(settings)
    # The internal listener serves Go and the harness; the external one serves
    # connections that do not pass through Go (D22-7).
    internal = uvicorn.Config(
        app,
        host=settings.server.binding_host,
        port=settings.server.port,
    )
    external = uvicorn.Config(
        create_external_app(app),
        host=settings.external_server.binding_host,
        port=settings.external_server.port,
        lifespan="off",
    )
    asyncio.run(serve([uvicorn.Server(internal), uvicorn.Server(external)]))


if __name__ == "__main__":
    main()
