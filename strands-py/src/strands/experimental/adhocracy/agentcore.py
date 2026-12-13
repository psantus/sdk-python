"""Helpers to reach Adhocracy workers hosted on Amazon Bedrock AgentCore Runtime over A2A.

This module needs the ``a2a`` extra. It signs requests with SigV4 and sends the runtime session header, so every worker
of one Adhocracy session lands on the runtime session named after the Adhocracy session id.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from urllib.parse import quote

import boto3
import httpx
from a2a.client import ClientConfig
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

SESSION_HEADER = "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id"
SIGNING_NAME = "bedrock-agentcore"


def runtime_endpoint(region: str, runtime_arn: str, qualifier: str | None = None) -> str:
    """Return the A2A invocation URL of an AgentCore runtime.

    Args:
        region: AWS region of the runtime.
        runtime_arn: ARN of the agent runtime.
        qualifier: Optional endpoint qualifier. The default endpoint is used when omitted.
    """
    url = f"https://bedrock-agentcore.{region}.amazonaws.com/runtimes/{quote(runtime_arn, safe='')}/invocations"
    return f"{url}?qualifier={quote(qualifier, safe='')}" if qualifier else url


class SigV4HttpxAuth(httpx.Auth):
    """Sign every httpx request with AWS Signature Version 4."""

    requires_request_body = True

    def __init__(self, boto_session: boto3.Session, region: str, service: str = SIGNING_NAME) -> None:
        """Initialize the signer.

        Args:
            boto_session: Session that supplies credentials. They are read on each request, so refreshed
                credentials are picked up.
            region: Signing region.
            service: Signing name of the target service.
        """
        self._boto_session = boto_session
        self._region = region
        self._service = service

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        """Add SigV4 headers to the request."""
        credentials = self._boto_session.get_credentials()
        if credentials is None:
            raise RuntimeError("no AWS credentials available to sign the request")
        headers = {
            key: value
            for key, value in request.headers.items()
            if key.lower() not in {"connection", "accept-encoding", "authorization"}
        }
        aws_request = AWSRequest(method=request.method, url=str(request.url), data=request.content, headers=headers)
        SigV4Auth(credentials.get_frozen_credentials(), self._service, self._region).add_auth(aws_request)
        for name, value in aws_request.headers.items():
            request.headers[name] = value
        yield request


def client_config_factory(
    boto_session: boto3.Session,
    region: str,
    *,
    timeout: float = 300.0,
) -> Callable[[str], ClientConfig]:
    """Return a factory that builds a signed A2A client configuration for one Adhocracy session.

    Pass the result as ``client_config_factory`` to ``A2AMemberCycleTransportFactory``.

    Args:
        boto_session: Session that supplies credentials.
        region: Region of the runtimes.
        timeout: HTTP timeout in seconds. Member cycles call a model, so keep it generous.
    """

    def build(session_id: str) -> ClientConfig:
        client = httpx.AsyncClient(
            auth=SigV4HttpxAuth(boto_session, region),
            headers={SESSION_HEADER: session_id},
            timeout=timeout,
        )
        return ClientConfig(httpx_client=client)

    return build
