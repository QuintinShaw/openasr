import hashlib
import io
import unittest
from unittest.mock import patch
from urllib.request import Request

from verify_china import ChinaRoute, check

URL = "https://dl.openasr.org/core/v0.2.3/fixture.zip"
CNB = "https://cnb.cool/openasr/openasr/-/releases/download/v0.2.3/fixture.zip"
DIGEST = hashlib.sha256(b"ab").hexdigest()


def response(data, status=200):
    stream = io.BytesIO(data)
    stream.url = CNB
    stream.status = status
    stream.headers = {"Content-Range": "bytes 0-0/2"}
    return stream


class ChinaTests(unittest.TestCase):
    def test_redirect(self):
        req = Request(URL.replace(".org/", ".cn/"))
        handler = ChinaRoute()
        self.assertEqual(handler.redirect_request(req, None, 302, "", {}, CNB).full_url, CNB)
        for destination in (CNB + "x", CNB.replace("https:", "http:"), "https://example.com"):
            with self.assertRaises(ValueError):
                handler.redirect_request(req, None, 302, "", {}, destination)

    @patch("verify_china.urllib.request.build_opener")
    def test_matching_bytes(self, opener):
        opener.return_value.open.side_effect = [response(b"a", 206), response(b"ab")]
        self.assertEqual(check(URL, 2, DIGEST), (200, 2))

    @patch("verify_china.urllib.request.build_opener")
    def test_fail_closed(self, opener):
        for bad in (b"aa", b"a", b"abc"):
            opener.return_value.open.side_effect = [response(b"a", 206), response(bad)]
            with self.assertRaises(ValueError):
                check(URL, 2, DIGEST)
        opener.return_value.open.side_effect = [response(b"a", 200)]
        with self.assertRaises(ValueError):
            check(URL, 2, DIGEST)
