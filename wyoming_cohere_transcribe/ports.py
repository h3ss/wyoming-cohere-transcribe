"""TCP listener lifecycle helpers for the Wyoming service."""

import asyncio
import errno


async def find_available_port(host: str, preferred: int) -> int:
    """Return the preferred port, or an ephemeral port if it is occupied."""
    if not 0 <= preferred <= 65535:
        raise ValueError("port must be between 0 and 65535")

    async def probe(port: int):
        return await asyncio.start_server(
            lambda reader, writer: None, host=host, port=port
        )

    try:
        server = await probe(preferred)
    except OSError:
        if preferred == 0:
            raise
        server = await probe(0)

    try:
        return server.sockets[0].getsockname()[1]
    finally:
        server.close()
        await server.wait_closed()


async def start_tcp_server(server, handler_factory, auto_port: bool = False):
    """Bind the actual Wyoming listener and return its asyncio server."""
    try:
        await server.start(handler_factory)
    except OSError as exc:
        if not auto_port or exc.errno != errno.EADDRINUSE:
            raise
        server.port = 0
        await server.start(handler_factory)

    listener = server._server
    server.port = listener.sockets[0].getsockname()[1]
    return listener


async def serve_tcp_server(server, listener) -> None:
    """Serve an already-bound listener with Wyoming's stop-signal behavior."""
    server._register_stop_signal()
    try:
        await listener.serve_forever()
    except asyncio.CancelledError:
        if not server._stop_requested:
            raise
    finally:
        server._unregister_stop_signal()
