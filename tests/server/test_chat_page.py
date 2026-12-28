"""Step 117: the chat page: only its own script may run, nothing comes from other servers, and no text is ever parsed as HTML."""
import base64
import hashlib
import re

from ember.server.app import chat_page


def test_page():
    page, headers = chat_page()
    script = re.search(r"<script>(.*?)</script>", page, re.S)[1]
    policy = headers["Content-Security-Policy"]
    assert base64.b64encode(hashlib.sha256(script.encode()).digest()).decode() in policy
    assert "default-src 'none'" in policy and "connect-src 'self'" in policy
    assert page.count("<script") == 1 and not re.search(r"https?://|//[a-z]+\.", page)
    for way in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "DOMParser", "createContextualFragment", "eval(", "srcdoc", "href"):
        assert way not in page, way
    assert not re.search(r"<[^>]*\son\w+=", page.split("<script>")[0])         # no handlers in the HTML: the policy forbids them
