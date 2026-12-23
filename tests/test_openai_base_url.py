import pytest

from src.pipeline.evaluation import openai_base_url


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8000",
        "http://localhost:8000/",
        "http://localhost:8000/v1",
        "http://localhost:8000/v1/",
    ],
)
def test_openai_base_url_appends_v1_once(url):
    assert openai_base_url(url) == "http://localhost:8000/v1"
