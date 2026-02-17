from src.utils import page_label_from_metadata

class DummyDoc:
    def __init__(self, content: str, metadata: dict):
        self.page_content = content
        self.metadata = metadata

def test_page_label_fallback():
    md = {"page": 0}
    assert page_label_from_metadata(md) == 1