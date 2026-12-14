from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import socket
import unittest
import aiohttp
from aiohttp import web
import numpy as np
from connection_file import new_connection_token
from protocol import HEADER
from server import make_app
from rtx_stream import probe


class LoopbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_websocket_with_synthetic_renderer_and_reference(self):
        token = new_connection_token()
        oracle = SimpleNamespace(artifact={'sha256':'test'}, infer=lambda x: np.zeros((1,3,80,80)))
        info = dict(backend='tensorrt', protocol=1, models=['adore'], revisions={'adore':'test'})
        renderer = SimpleNamespace(info=info, backend='tensorrt', missing_profiles=lambda *a:[],
                                   frame_revision=0, last_gpu={'inferenceMs':1})
        def render(data, model, transport, allow_repeat):
            idx = HEADER.unpack_from(data)[1]
            duplicate = allow_repeat and idx == 1
            renderer.last_reused = duplicate
            renderer.frame_revision += 1
            header = HEADER.pack(0x34435341 if duplicate else 0x33435341,idx,80,80,80,80)
            return header + (b'' if duplicate else bytes(80*80*3)), 1
        renderer.render = render
        with ThreadPoolExecutor(1) as executor, socket.socket() as sock:
            sock.bind(('127.0.0.1',0))
            port = sock.getsockname()[1]
            runner = web.AppRunner(make_app(renderer, executor, token, port))
            await runner.setup()
            try:
                await web.SockSite(runner, sock).start()
                async with aiohttp.ClientSession() as client:
                    url = f'http://127.0.0.1:{port}/stream?model=adore&transport=rgb&repeat=1'
                    async with client.ws_connect(url) as ws:
                        await ws.send_str(token)
                        result = await probe(ws, 'adore', (40,40), 3, oracle)
                self.assertTrue(all(e['exact'] for e in result['referenceErrors']))
                self.assertEqual(renderer.frame_revision, 6)
                self.assertEqual(result['stages']['inferenceMs']['mean'], 1)
            finally:
                await runner.cleanup()
