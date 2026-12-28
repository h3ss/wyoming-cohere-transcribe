import asyncio

from wyoming_cohere_transcribe.ports import find_available_port


async def _start_server(port=0):
    return await asyncio.start_server(lambda reader, writer: None, "127.0.0.1", port)


async def test_find_available_port_uses_preferred_port_when_free():
    blocker = await _start_server()
    preferred = blocker.sockets[0].getsockname()[1]
    blocker.close()
    await blocker.wait_closed()

    selected = await find_available_port("127.0.0.1", preferred)

    assert selected == preferred


async def test_find_available_port_falls_back_when_preferred_port_is_occupied():
    blocker = await _start_server()
    preferred = blocker.sockets[0].getsockname()[1]
    try:
        selected = await find_available_port("127.0.0.1", preferred)

        assert selected != preferred
        probe = await _start_server(selected)
        probe.close()
        await probe.wait_closed()
    finally:
        blocker.close()
        await blocker.wait_closed()


async def test_find_available_port_supports_ephemeral_port_request():
    selected = await find_available_port("127.0.0.1", 0)

    assert selected > 0
    probe = await _start_server(selected)
    probe.close()
    await probe.wait_closed()


async def test_start_tcp_server_binds_before_returning_and_falls_back_on_eaddrinuse():
    from wyoming.server import AsyncTcpServer

    from wyoming_cohere_transcribe.ports import start_tcp_server

    blocker = await _start_server()
    preferred = blocker.sockets[0].getsockname()[1]
    server = AsyncTcpServer("127.0.0.1", preferred)
    listener = None
    probe = None
    try:
        listener = await start_tcp_server(server, lambda reader, writer: None, True)

        assert server.port != preferred
        assert listener.sockets[0].getsockname()[1] == server.port
        try:
            probe = await _start_server(server.port)
        except OSError:
            pass
        else:
            raise AssertionError("the selected port was not held by the actual listener")
    finally:
        if probe is not None:
            probe.close()
            await probe.wait_closed()
        if listener is not None:
            listener.close()
            await listener.wait_closed()
        blocker.close()
        await blocker.wait_closed()
