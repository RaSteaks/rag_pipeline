"""Resolve the browser's HTTP origin and mount point at a trusted reverse proxy."""

import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

DEFAULT_PORT = {"http": 80, "https": 443}
AUTHORITY = re.compile(r"(\[[0-9a-fA-F:.]+\]|[a-zA-Z0-9_.-]+)(?::([0-9]{1,5}))?")
FORWARDED = ("x-forwarded-for", "x-forwarded-proto", "x-forwarded-host", "x-forwarded-port")
PROXY_HEADERS = (*FORWARDED, "forwarded", "x-real-ip", "x-forwarded-prefix")


def mount_path(value: str) -> str:
    if value in ("", "/"):
        return ""
    # The same value goes into URLs, HTML and Set-Cookie Path. Reject escapes,
    # dot segments and separators that browsers and proxies normalize differently.
    if not re.fullmatch(r"(?:/[a-zA-Z0-9._~-]+)+/?", value) or any(
        segment in (".", "..") for segment in value.split("/")
    ):
        raise ValueError("无效的反向代理路径前缀。")
    return value.removesuffix("/")


def authority(value: str, scheme: str, port: str = "") -> str:
    match = AUTHORITY.fullmatch(value)
    if not match or scheme not in DEFAULT_PORT:
        raise ValueError("无效的站点地址。")
    host, explicit = match.groups()
    host = host.lower()
    if host.startswith("["):
        host = f"[{ipaddress.IPv6Address(host[1:-1])}]"
    port = port or explicit
    if not port:
        return host
    if not re.fullmatch("[0-9]{1,5}", port) or not 1 <= int(port) <= 65535:
        raise ValueError("无效的站点端口。")
    return host if int(port) == DEFAULT_PORT[scheme] else f"{host}:{int(port)}"


def base_url(value: str) -> str:
    """Normalize a fixed external URL without credentials, query or fragment."""
    if not value:
        return ""
    if re.search(r"[\x00-\x20\x7f?#]", value):
        raise ValueError("无效的外部地址。")
    url = urlsplit(value)
    return f"{url.scheme}://{authority(url.netloc, url.scheme)}{mount_path(url.path)}"


def client_address(value):
    # Both bare IPv6 and the bracketed address:port form occur in proxy chains.
    if value.startswith("["):
        host, separator, port = value[1:].partition("]")
        if not separator or port and not re.fullmatch(r":[0-9]+", port):
            raise ValueError
        return ipaddress.IPv6Address(host)
    if value.count(":") == 1:
        value, port = value.split(":")
        if not port.isdecimal():
            raise ValueError
    return ipaddress.ip_address(value)


@dataclass(frozen=True)
class Connection:
    source: str
    scheme: str
    host: str
    prefix: str
    trusted: bool
    forwarded: bool

    @property
    def origin(self):
        return f"{self.scheme}://{self.host}"


def connection(request, access):
    peer = request.client.host if request.client else ""
    networks = [ipaddress.ip_network(net, strict=False) for net in access.trusted_proxies]

    def trusted(address):
        return (access.mode == "proxy" and address.is_loopback) or any(
            address in net for net in networks
        )

    try:
        accepts = trusted(ipaddress.ip_address(peer))
    except ValueError:
        accepts = False

    headers = request.headers
    scheme = request.scope["scheme"]
    host = headers.get("host", "")
    prefix = mount_path(request.scope.get("root_path", ""))
    received = any(k in headers for k in PROXY_HEADERS)
    if not accepts or not received:
        return Connection(peer, scheme, authority(host, scheme), prefix, accepts, False)

    def values(name):
        return [part.strip() for field in headers.getlist(name) for part in field.split(",")]

    # Do not fill gaps in X-Forwarded-* with an unrelated Forwarded header
    # that an X-Forwarded-* proxy may have passed through from the client.
    standard = []
    if "forwarded" in headers and not any(k in headers for k in FORWARDED):
        for entry in values("forwarded"):
            fields = {}
            for pair in entry.split(";"):
                key, _, value = pair.strip().partition("=")
                if value.startswith('"') and value.endswith('"'):
                    value = value[1:-1]
                fields[key.lower()] = value
            standard.append(fields)
    addresses = [entry.get("for", "") for entry in standard] or values("x-forwarded-for")
    if not addresses and "x-real-ip" in headers:
        addresses = [headers["x-real-ip"]]

    # Count only hops added by known proxies, starting with the socket peer.
    # A gateway may overwrite a header (one value) or append a value per hop.
    source = peer
    hops = 1
    for hops, address in enumerate(reversed(addresses), 1):
        try:
            ip = client_address(address)
        except ValueError:
            break
        source = str(ip)
        if not trusted(ip):
            break

    def forwarded(key):
        if standard and key in ("host", "proto"):
            return standard[-hops].get(key, "")
        parts = values("x-forwarded-" + key)
        return parts[-min(hops, len(parts))] if parts else ""

    if access.proxy_url:
        url = urlsplit(access.proxy_url)
        return Connection(source, url.scheme, url.netloc, url.path, True, True)
    scheme = forwarded("proto").lower() or scheme
    external = forwarded("host")
    port = forwarded("port")
    # An explicit public host:port survives a second proxy listening on a
    # different port. Otherwise X-Forwarded-Port can replace the backend port.
    if ":" in external.rsplit("]", 1)[-1]:
        port = ""
    host = authority(external or host, scheme, port)
    prefix = mount_path(forwarded("prefix") or prefix)
    return Connection(source, scheme, host, prefix, True, True)
