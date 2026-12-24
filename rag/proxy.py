"""Download subprocesses only. The recovery supervisor must use the standard library alone."""

import os
import urllib.request
from typing import Literal

ProxyMode = Literal["auto", "system", "tun"]


def system_proxies():
    # getproxies() skips the OS as soon as *any* proxy variable exists, even NO_PROXY alone.
    for name in ("getproxies_macosx_sysconf", "getproxies_registry"):
        reader = getattr(urllib.request, name, None)
        if reader:
            return reader()
    return {}


def download_environment(mode: ProxyMode, *, host=None):
    env = os.environ.copy()
    if mode == "tun":
        # TUN operates below HTTP. A second proxy here can loop back into the tunnel.
        for name in list(env):
            if name.lower() in {"http_proxy", "https_proxy", "all_proxy", "pip_proxy", "no_proxy"}:
                del env[name]
        env["NO_PROXY"] = env["no_proxy"] = "*"
        return env

    inherited = urllib.request.getproxies_environment()
    native = system_proxies()
    sources = (native, inherited) if mode == "system" else (inherited, native)
    bypass = inherited.get("no", "")
    # Git does not read the desktop proxy exception list. Keep those exceptions scoped to origin.
    if host and native and bypass != "*":
        skip = getattr(urllib.request, "proxy_bypass_macosx_sysconf", None)
        skip = skip or getattr(urllib.request, "proxy_bypass_registry", None)
        if skip and skip(host):
            bypass = ",".join(filter(None, (bypass, host)))
    if bypass != "*":
        bypass = ",".join(filter(None, (bypass, "localhost", "127.0.0.1", "::1")))
    env["NO_PROXY"] = env["no_proxy"] = bypass

    for scheme in ("http", "https"):
        for source in sources:
            proxy = source.get(scheme) or source.get("all") or source.get("socks")
            if not proxy and scheme == "https":
                # A single HTTP proxy can also tunnel HTTPS via CONNECT.
                proxy = source.get("http")
            if not proxy:
                continue
            if proxy.startswith("socks://"):
                proxy = "socks5h://" + proxy.removeprefix("socks://")
            elif "://" not in proxy:
                proxy = "http://" + proxy
            env[scheme + "_proxy"] = env[scheme.upper() + "_PROXY"] = proxy
            break
    if mode == "system" and env.get("https_proxy"):
        for name in ("PIP_PROXY", "pip_proxy"):
            env.pop(name, None)
    return env
