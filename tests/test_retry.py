"""Retry behavior for Crawl4AI transient errors."""

from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from tenacity import wait_none
from trawlr.crawling import operations as crawl_operations



@pytest.fixture(autouse=True)
def _no_retry_backoff():
    """Skip exponential backoff sleeps during tests."""
    original = crawl_operations._crawl_post.retry.wait
    crawl_operations._crawl_post.retry.wait = wait_none()
    yield
    crawl_operations._crawl_post.retry.wait = original


def _fake_5xx_response() -> httpx.Response:
    req = httpx.Request("POST", "http://crawl4ai:11235/crawl")
    return httpx.Response(503, request=req)


def _fake_success_response() -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.aread = AsyncMock(return_value=b'{"markdown":"content"}\n{"status":"completed"}\n')
    return resp


class TestIsRetryableCrawlError:
    def test_5xx_is_retryable(self):
        exc = httpx.HTTPStatusError("bad", request=MagicMock(), response=_fake_5xx_response())
        assert crawl_operations._is_retryable_crawl_error(exc) is True

    def test_4xx_is_not_retryable(self):
        req = httpx.Request("POST", "http://crawl4ai:11235/crawl")
        exc = httpx.HTTPStatusError(
            "bad", request=req, response=httpx.Response(404, request=req),
        )
        assert crawl_operations._is_retryable_crawl_error(exc) is False

    def test_transport_error_is_retryable(self):
        exc = httpx.ConnectError("refused")
        assert crawl_operations._is_retryable_crawl_error(exc) is True

    def test_timeout_is_retryable(self):
        exc = httpx.ReadTimeout("slow")
        assert crawl_operations._is_retryable_crawl_error(exc) is True

    def test_unrelated_error_is_not_retryable(self):
        assert crawl_operations._is_retryable_crawl_error(ValueError("nope")) is False


@pytest.mark.asyncio
async def test_crawl_post_retries_on_5xx_then_succeeds():
    """A transient 5xx should trigger retry, not kill the scrape."""
    fail_resp = MagicMock()
    fail_resp.raise_for_status = MagicMock(
        side_effect=httpx.HTTPStatusError(
            "boom", request=MagicMock(), response=_fake_5xx_response(),
        ),
    )
    success_resp = _fake_success_response()

    mock_client = MagicMock()
    mock_client.post = AsyncMock(side_effect=[fail_resp, success_resp])

    data = await crawl_operations._crawl_post(mock_client, "https://example.com", priority=8)

    assert data == {"results": [{"markdown": "content"}]}
    assert mock_client.post.call_count == 2


@pytest.mark.asyncio
async def test_crawl_post_does_not_retry_on_4xx():
    """4xx errors are caller bugs, not transient — fail fast."""
    req = httpx.Request("POST", "http://crawl4ai:11235/crawl")
    fail_resp = MagicMock()
    fail_resp.raise_for_status = MagicMock(
        side_effect=httpx.HTTPStatusError(
            "bad input", request=req, response=httpx.Response(400, request=req),
        ),
    )

    mock_client = MagicMock()
    mock_client.post = AsyncMock(return_value=fail_resp)

    with pytest.raises(httpx.HTTPStatusError):
        await crawl_operations._crawl_post(mock_client, "https://example.com", priority=8)

    assert mock_client.post.call_count == 1


@pytest.mark.asyncio
async def test_crawl_post_raises_on_failed_stream_status():
    fail_resp = MagicMock()
    fail_resp.raise_for_status = MagicMock()
    fail_resp.aread = AsyncMock(return_value=b'{"status":"failed","error":"boom"}\n')

    mock_client = MagicMock()
    mock_client.post = AsyncMock(return_value=fail_resp)

    with pytest.raises(ValueError, match="boom"):
        await crawl_operations._crawl_post(mock_client, "https://example.com", priority=8)


@pytest.mark.asyncio
async def test_crawl_post_authenticates_to_crawl4ai(monkeypatch):
    """The private Crawl4AI request carries the configured static token."""
    success_resp = _fake_success_response()
    mock_client = MagicMock()
    mock_client.post = AsyncMock(return_value=success_resp)
    monkeypatch.setattr("trawlr.crawling.operations.CRAWL4AI_API_TOKEN", "internal-token")

    await crawl_operations._crawl_post(mock_client, "https://example.com", priority=8)

    assert mock_client.post.await_args.kwargs["headers"] == {
        "Authorization": "Bearer internal-token",
    }
