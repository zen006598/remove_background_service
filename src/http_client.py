import aiohttp
from typing import Optional
import asyncio
import tempfile
import os
import ssl

# 創建寬鬆的 SSL 上下文以處理某些證書缺少標準字段的情況
ssl_ctx = ssl.create_default_context()
ssl_ctx.check_hostname = False
ssl_ctx.verify_mode = ssl.CERT_NONE


class HttpClient:
    """HTTP client with connection pool management"""

    def __init__(
        self,
        timeout: int = 30,
        max_connections: int = 100,
        max_connections_per_host: int = 30,
        keepalive_timeout: int = 30,
    ):
        """Initialize HTTP client

        Args:
            timeout: Request timeout in seconds, default 30
            max_connections: Maximum connections in pool, default 100
            max_connections_per_host: Maximum connections per host, default 30
            keepalive_timeout: Keep-alive timeout in seconds, default 30
        """
        self._session: Optional[aiohttp.ClientSession] = None
        self._timeout = aiohttp.ClientTimeout(total=timeout)

        # Connection pool configuration
        self._connector = aiohttp.TCPConnector(
            limit=max_connections,
            limit_per_host=max_connections_per_host,
            ttl_dns_cache=300,  # DNS cache for 5 minutes
            keepalive_timeout=keepalive_timeout,
            enable_cleanup_closed=True,  # Auto cleanup closed connections
        )

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create session"""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                connector=self._connector,
                timeout=self._timeout,
            )
        return self._session

    async def download_image_to_file(self, url: str, suffix: str = ".jpeg") -> str:
        """Download image from URL and save to temp file

        Args:
            url: Image URL
            suffix: File extension, default ".jpg"

        Returns:
            Path to the temporary file containing the downloaded image

        Raises:
            aiohttp.ClientError: Network request error
            asyncio.TimeoutError: Request timeout
        """
        session = await self._get_session()

        async with session.get(url, ssl=ssl_ctx) as response:
            response.raise_for_status()  # Raise exception if status is not 2xx
            image_data = await response.read()

            # Create temp file and write image data
            fd, temp_path = tempfile.mkstemp(suffix=suffix)
            try:
                os.write(fd, image_data)
            finally:
                os.close(fd)

            return temp_path

    async def get(self, url: str, **kwargs) -> aiohttp.ClientResponse:
        """Send GET request

        Args:
            url: Request URL
            **kwargs: Additional request parameters (e.g. headers, params)

        Returns:
            aiohttp.ClientResponse object
        """
        session = await self._get_session()
        return await session.get(url, **kwargs)

    async def close(self):
        """Close HTTP client and release resources"""
        if self._session and not self._session.closed:
            await self._session.close()
            # Wait for connections to fully close
            await asyncio.sleep(0.25)

    async def __aenter__(self):
        """Support async with syntax"""
        await self._get_session()
        return self

    async def __aexit__(self, _exc_type, _exc_val, _exc_tb):
        """Support async with syntax"""
        await self.close()


# Global singleton instance (optional)
_global_client: Optional[HttpClient] = None


def get_global_client() -> HttpClient:
    """Get global HTTP client instance (singleton pattern)

    Returns:
        HttpClient instance
    """
    global _global_client
    if _global_client is None:
        _global_client = HttpClient()
    return _global_client


async def close_global_client():
    """Close global HTTP client"""
    global _global_client
    if _global_client is not None:
        await _global_client.close()
        _global_client = None