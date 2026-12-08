# Security Policy

## Local-First Security Defaults

HeavyMetal is designed to run safely as a persistent local background daemon on macOS laptops and workstations:

- **Loopback-only binding by default:** `hm serve` binds to `localhost` (`127.0.0.1` + `::1`) unless explicitly overridden with `--host` or `server.host`.
- **Local File Inclusion (LFI) protection:** `file://` and local filesystem image paths are **disabled by default** over HTTP (`allow_local_file_images: false`) and only accept `data:image/...;base64,...` URIs unless explicitly opted in.
- **CORS disabled by default:** `cors_origins` defaults to `[]` (no cross-origin browser requests allowed) in generated service configs.
- **Strict model validation:** `strict_model_validation` defaults to `true`, returning HTTP `404` for unregistered model IDs.
- **Optional API authentication:** Set `HM_API_KEY` (or `server.api_key` / `server.api_key_env` in `~/.config/heavymetal/config.json`) to require `Authorization: Bearer <token>` or `x-api-key: <token>` on all inference, model, metrics, and control endpoints. `GET /health` remains unauthenticated for local health probes and menu bar telemetry.
- **Checkpoint integrity & path safety:** `hm pull` verifies BLAKE3 checksums recorded in `manifest.json`, rejects path-traversal entries, and refuses destructive removals outside managed model directories unless explicitly forced.
- **Remote access recommendation:** If you want to reach HeavyMetal from another personal device (iPhone, iPad, or second Mac), prefer a private overlay tunnel (such as Tailscale Serve or SSH port forwarding) paired with `HM_API_KEY` rather than binding directly to `0.0.0.0` on untrusted networks.

## Reporting a Vulnerability

If you discover a security vulnerability in HeavyMetal (such as an HTTP parser issue, path traversal, memory safety bug, or authentication bypass):

1. **Please do not open a public issue with exploit details.**
2. Report it privately through GitHub Security Advisories ("Report a vulnerability" under the repository's **Security** tab).
3. Include a minimal reproduction, affected version (`hm version`), and macOS / hardware details.

We aim to acknowledge reports within 72 hours and provide a fix or mitigation promptly.
