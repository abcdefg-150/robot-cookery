import base64
import http.client
import json
from pathlib import Path
import sys
import threading
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
from eval_common import checked_actions, request_prefix
from http_service import make_handler, ThreadingHTTPServer


class ServiceTests(unittest.TestCase):
    def test_rtc(self):
        prefix = np.ones((6, 14))
        self.assertEqual(
            request_prefix({"rtc_prefix_actions": prefix}, "prefix").shape, (6, 14)
        )
        with self.assertRaises(ValueError):
            request_prefix({"rtc_prefix_actions": np.zeros((7, 14))}, "prefix")
        for x in [np.zeros((16, 14)), np.full((16, 14), np.nan), np.zeros((15, 14))]:
            with self.assertRaises(ValueError):
                checked_actions(x, prefix)
        self.assertEqual(checked_actions(np.ones((16, 14)), prefix).shape, (16, 14))

    def test_http_contract(self):
        class Stub:
            metadata = {"rtc": "prefix"}

            def infer(self, obs):
                assert obs["observation/image"] == b"frame"
                return {"actions": np.ones((16, 14))}

        with ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(Stub(), "pepper_rtc")
        ) as httpd:
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:

                def call(path, body=None):
                    conn = http.client.HTTPConnection(*httpd.server_address, timeout=3)
                    try:
                        conn.request(
                            "GET" if body is None else "POST",
                            path,
                            None if body is None else json.dumps(body),
                        )
                        res = conn.getresponse()
                        return res.status, json.loads(res.read())
                    finally:
                        conn.close()

                self.assertTrue(call("/health")[1]["ready"])
                self.assertEqual(call("/infer", {"profile": "other"})[0], 400)
                request = {
                    "profile": "pepper_rtc",
                    "observation/state": [0] * 14,
                    "__image_encoding__": "jpeg",
                    "prompt": "test",
                }
                for camera in ("image", "left_wrist_image", "right_wrist_image"):
                    request["observation/" + camera] = base64.b64encode(
                        b"frame"
                    ).decode()
                status, payload = call("/infer", request)
                self.assertEqual(status, 200)
                self.assertEqual(np.shape(payload["actions"]), (16, 14))
            finally:
                httpd.shutdown()
                thread.join()
