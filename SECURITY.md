# Security Policy

## Prototype Scope

The K-Slayers web dashboard (`server.py`) is an unauthenticated local simulation prototype intended strictly for loopback (`127.0.0.1`) demonstration. All readings shown in the dashboard are simulated substation telemetry (`sim/`).

## Before Network Deployment

If deploying beyond `127.0.0.1`:
1. Put `server.py` behind a TLS/HTTPS reverse proxy.
2. Add authentication (`Bearer` token or signed `HttpOnly`, `SameSite=Strict` session cookies) and enforce an explicit `TrustedHostMiddleware` host allowlist.
3. Never commit API keys, `.env` files, or credentials to this public repository.
