"""Modal Serverless vLLM V1 + XGrammar + GPU Memory Snapshots ($30/mo free credit).

Uses Modal >= 1.6.4 ``@app.cls`` with ``enable_memory_snapshot=True`` and
``experimental_options={"enable_gpu_snapshot": True}``:
  - ``@modal.enter(snap=True)`` boots ``vllm serve`` with sleep mode, LoRA, and
    XGrammar guided decoding, warms up CUDA graphs, and sleeps at level 1 before
    capturing the GPU snapshot.
  - ``@modal.enter()`` calls ``POST /wake_up`` on snapshot restore.
  - ``@modal.asgi_app()`` exposes ``GET /health`` (probing local vLLM liveness)
    and Bearer-authenticated ``POST /v1/chat/completions`` (JSON + SSE).

Zero top-level third-party imports (except optional ``modal``) so ``--dry-run``
and offline unit tests run with standard library Python only.
"""

from __future__ import annotations

import argparse
import hmac
import inspect
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

APP_NAME = "gw-modal-vllm"
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_QUANTIZATION = "fp8"
SUPPORTED_QUANTIZATIONS = frozenset({"fp8", "awq"})
DEFAULT_GPU = "L4"
DEFAULT_MAX_CONTAINERS = 1
DEFAULT_SCALEDOWN_WINDOW = 120
DEFAULT_MAX_LORAS = 4
DEFAULT_STRUCTURED_OUTPUTS_BACKEND = "xgrammar"
DEFAULT_GUIDED_DECODING_BACKEND = DEFAULT_STRUCTURED_OUTPUTS_BACKEND
VLLM_HOST = "127.0.0.1"
VLLM_PORT = 8000
HF_CACHE_VOLUME_NAME = "gw-hf-cache"
ARTIFACTS_VOLUME_NAME = "gw-train-artifacts"
VLLM_READY_TIMEOUT_SEC = 300.0
LOCAL_HEALTH_PROBE_TIMEOUT_SEC = 1.5
MAX_REQUEST_BYTES = 1024 * 1024


def resolve_serving_config(
    model: str | None = None,
    quantization: str | None = None,
    max_loras: int = DEFAULT_MAX_LORAS,
    gpu: str | None = None,
) -> dict[str, Any]:
    """Resolve and validate Modal vLLM serving configuration."""
    resolved_model = (model or os.environ.get("MODAL_VLLM_MODEL") or DEFAULT_MODEL).strip()
    if not resolved_model:
        raise ValueError("MODAL_VLLM_MODEL must not be empty")

    resolved_quant = (
        quantization or os.environ.get("MODAL_VLLM_QUANTIZATION") or DEFAULT_QUANTIZATION
    ).strip().lower()
    if resolved_quant not in SUPPORTED_QUANTIZATIONS:
        raise ValueError(
            f"Unsupported quantization {resolved_quant!r}; expected one of "
            f"{sorted(SUPPORTED_QUANTIZATIONS)}"
        )

    if isinstance(max_loras, bool) or not isinstance(max_loras, int) or max_loras < 1:
        raise ValueError(f"max_loras must be a positive integer, got {max_loras!r}")

    resolved_gpu = (gpu or os.environ.get("MODAL_VLLM_GPU") or DEFAULT_GPU).strip()
    if not resolved_gpu:
        raise ValueError("MODAL_VLLM_GPU must not be empty")

    secret_name = os.environ.get("MODAL_VLLM_SECRET_NAME", "").strip() or None

    return {
        "model": resolved_model,
        "quantization": resolved_quant,
        "max_loras": max_loras,
        "gpu": resolved_gpu,
        "secret_name": secret_name,
    }


def build_vllm_command(
    model: str | None = None,
    quantization: str | None = None,
    max_loras: int = DEFAULT_MAX_LORAS,
    lora_modules: list[str] | None = None,
    gpu: str | None = None,
) -> list[str]:
    """Build the ``vllm serve`` CLI command with sleep mode, LoRA, and XGrammar."""
    cfg = resolve_serving_config(
        model=model,
        quantization=quantization,
        max_loras=max_loras,
        gpu=gpu,
    )
    cmd = [
        "vllm",
        "serve",
        cfg["model"],
        "--quantization",
        cfg["quantization"],
        "--enable-lora",
        "--max-loras",
        str(cfg["max_loras"]),
        "--structured-outputs-config.backend",
        DEFAULT_STRUCTURED_OUTPUTS_BACKEND,
        "--enable-sleep-mode",
        "--host",
        VLLM_HOST,
        "--port",
        str(VLLM_PORT),
    ]
    if lora_modules:
        cmd.extend(["--lora-modules", *lora_modules])
    return cmd


def get_serving_spec(
    model: str | None = None,
    quantization: str | None = None,
    max_loras: int = DEFAULT_MAX_LORAS,
    gpu: str | None = None,
) -> dict[str, Any]:
    """Return a pure-Python specification of the Modal vLLM GPU snapshot deployment."""
    cfg = resolve_serving_config(
        model=model,
        quantization=quantization,
        max_loras=max_loras,
        gpu=gpu,
    )
    vllm_cmd = build_vllm_command(
        model=cfg["model"],
        quantization=cfg["quantization"],
        max_loras=cfg["max_loras"],
        gpu=cfg["gpu"],
    )
    return {
        "app_name": APP_NAME,
        "gpu": cfg["gpu"],
        "max_containers": DEFAULT_MAX_CONTAINERS,
        "scaledown_window": DEFAULT_SCALEDOWN_WINDOW,
        "enable_memory_snapshot": True,
        "enable_gpu_snapshot": True,
        "experimental_options": {"enable_gpu_snapshot": True},
        "secret_name": cfg["secret_name"],
        "volumes": {
            "/root/.cache/huggingface": HF_CACHE_VOLUME_NAME,
            "/artifacts": ARTIFACTS_VOLUME_NAME,
        },
        "model": cfg["model"],
        "quantization": cfg["quantization"],
        "enable_lora": True,
        "max_loras": cfg["max_loras"],
        "structured_outputs_backend": DEFAULT_STRUCTURED_OUTPUTS_BACKEND,
        "guided_decoding_backend": DEFAULT_STRUCTURED_OUTPUTS_BACKEND,
        "enable_sleep_mode": True,
        "vllm_host": VLLM_HOST,
        "vllm_port": VLLM_PORT,
        "vllm_cmd": vllm_cmd,
    }


def verify_bearer_token(auth_header: str | None, expected_token: str | None) -> bool:
    """Constant-time Bearer token check using ``hmac.compare_digest`` (fail-closed)."""
    expected = (expected_token or "").strip()
    if not expected or not auth_header:
        return False
    parts = auth_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    provided = parts[1].strip()
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _local_http_request(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout_sec: float = 10.0,
) -> tuple[int, bytes]:
    url = f"http://{VLLM_HOST}:{VLLM_PORT}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        with exc:
            err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Local vLLM {method} {path} returned HTTP {exc.code}: {err_body}") from exc


def _wait_for_vllm_ready(proc: subprocess.Popen[Any], timeout_sec: float = VLLM_READY_TIMEOUT_SEC) -> None:
    deadline = time.monotonic() + timeout_sec
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited prematurely with code {proc.returncode}")
        try:
            status, _ = _local_http_request("GET", "/health", timeout_sec=2.0)
            if status == 200:
                return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for local vLLM /health after {timeout_sec}s: {last_err}")


def _discover_lora_modules(
    artifacts_dir: Path = Path("/artifacts"),
    max_loras: int = DEFAULT_MAX_LORAS,
) -> list[str]:
    if not artifacts_dir.is_dir() or max_loras < 1:
        return []
    modules: list[str] = []
    for cfg_path in sorted(artifacts_dir.glob("*/final/adapter_config.json")):
        adapter_dir = cfg_path.parent
        name = adapter_dir.parent.name
        modules.append(f"{name}={adapter_dir}")
    return modules[:max_loras]


async def probe_local_vllm_health(
    vllm_base_url: str,
    gpu: str = DEFAULT_GPU,
    is_vllm_alive: Callable[[], bool] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Probe local vLLM subprocess and HTTP /health liveness (lazily imports httpx)."""
    if is_vllm_alive is not None and not is_vllm_alive():
        return 503, {
            "status": "unhealthy",
            "gpu": gpu,
            "snapshot_warm": False,
            "detail": "vLLM subprocess is not running",
        }

    import httpx

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(LOCAL_HEALTH_PROBE_TIMEOUT_SEC)
        ) as client:
            resp = await client.get(f"{vllm_base_url}/health")
        if resp.status_code == 200:
            return 200, {
                "status": "ok",
                "gpu": gpu,
                "snapshot_warm": True,
            }
        return 503, {
            "status": "unhealthy",
            "gpu": gpu,
            "snapshot_warm": False,
            "detail": f"Local vLLM /health returned HTTP {resp.status_code}",
        }
    except (httpx.HTTPError, OSError):
        return 503, {
            "status": "unhealthy",
            "gpu": gpu,
            "snapshot_warm": False,
            "detail": "Local vLLM /health probe failed",
        }


def create_fastapi_app(
    served_model: str,
    gpu: str = DEFAULT_GPU,
    is_vllm_alive: Callable[[], bool] | None = None,
) -> Any:
    """Create the FastAPI ASGI proxy app (imports fastapi and httpx lazily)."""
    import httpx
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, Response, StreamingResponse

    fastapi_app = FastAPI(title="gw-modal-vllm", version="0.1.0")
    vllm_base_url = f"http://{VLLM_HOST}:{VLLM_PORT}"

    @fastapi_app.get("/health")
    async def health() -> Response:
        status_code, body = await probe_local_vllm_health(
            vllm_base_url,
            gpu=gpu,
            is_vllm_alive=is_vllm_alive,
        )
        return JSONResponse(status_code=status_code, content=body)

    @fastapi_app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        expected_token = os.environ.get("MODAL_VLLM_AUTH_TOKEN", "")
        if not verify_bearer_token(request.headers.get("authorization"), expected_token):
            return JSONResponse(
                status_code=401,
                content={
                    "error": {
                        "message": "Invalid or missing Bearer token.",
                        "type": "authentication_error",
                        "code": "unauthorized",
                    }
                },
            )

        content_length_raw = request.headers.get("content-length")
        if content_length_raw is not None:
            try:
                content_length = int(content_length_raw)
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": {
                            "message": "Invalid Content-Length header.",
                            "type": "invalid_request_error",
                            "code": "invalid_content_length",
                        }
                    },
                )
            if content_length > MAX_REQUEST_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={
                        "error": {
                            "message": f"Request body exceeds maximum size of {MAX_REQUEST_BYTES} bytes.",
                            "type": "invalid_request_error",
                            "code": "payload_too_large",
                        }
                    },
                )

        if hasattr(request, "stream"):
            chunks = bytearray()
            async for chunk in request.stream():
                chunks.extend(chunk)
                if len(chunks) > MAX_REQUEST_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "error": {
                                "message": f"Request body exceeds maximum size of {MAX_REQUEST_BYTES} bytes.",
                                "type": "invalid_request_error",
                                "code": "payload_too_large",
                            }
                        },
                    )
            raw_body = bytes(chunks)
        else:
            raw_body = await request.body()
            if len(raw_body) > MAX_REQUEST_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={
                        "error": {
                            "message": f"Request body exceeds maximum size of {MAX_REQUEST_BYTES} bytes.",
                            "type": "invalid_request_error",
                            "code": "payload_too_large",
                        }
                    },
                )

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, json.JSONDecodeError):
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": "Request body must be valid JSON.",
                        "type": "invalid_request_error",
                        "code": "invalid_json",
                    }
                },
            )

        if not isinstance(payload, dict):
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": "Request body must be a JSON object.",
                        "type": "invalid_request_error",
                        "code": "invalid_request",
                    }
                },
            )

        if payload.get("model") in (None, "", "default"):
            payload["model"] = served_model

        is_stream = bool(payload.get("stream"))
        upstream_url = f"{vllm_base_url}/v1/chat/completions"

        def _timeout_response() -> Response:
            return JSONResponse(
                status_code=504,
                content={
                    "error": {
                        "message": "Upstream vLLM request timed out.",
                        "type": "timeout_error",
                        "code": "gateway_timeout",
                    }
                },
            )

        def _bad_gateway_response() -> Response:
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": "Upstream vLLM request failed.",
                        "type": "upstream_error",
                        "code": "bad_gateway",
                    }
                },
            )

        if is_stream:
            client = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)
            )
            stream_ctx = client.stream("POST", upstream_url, json=payload)
            try:
                upstream_resp = await stream_ctx.__aenter__()
            except httpx.TimeoutException:
                await client.aclose()
                return _timeout_response()
            except httpx.HTTPError:
                await client.aclose()
                return _bad_gateway_response()
            except Exception:
                await client.aclose()
                raise

            async def iter_sse() -> Any:
                try:
                    async for chunk in upstream_resp.aiter_raw():
                        yield chunk
                finally:
                    try:
                        await stream_ctx.__aexit__(None, None, None)
                    finally:
                        await client.aclose()

            return StreamingResponse(
                iter_sse(),
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "text/event-stream"),
            )

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)
            ) as client:
                upstream_resp = await client.post(upstream_url, json=payload)
                return Response(
                    content=upstream_resp.content,
                    status_code=upstream_resp.status_code,
                    media_type=upstream_resp.headers.get("content-type", "application/json"),
                )
        except httpx.TimeoutException:
            return _timeout_response()
        except httpx.HTTPError:
            return _bad_gateway_response()

    return fastapi_app


if modal is not None:
    _module_cfg = resolve_serving_config()
    app = modal.App(APP_NAME)
    hf_cache_vol = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)
    artifacts_vol = modal.Volume.from_name(ARTIFACTS_VOLUME_NAME, create_if_missing=True)

    vllm_image = modal.Image.debian_slim(python_version="3.11").pip_install(
        "vllm>=0.12.0",
        "xgrammar>=0.1.11",
        "fastapi>=0.115.0",
        "httpx>=0.28.0",
        "hf-transfer>=0.1.9",
    )
    if hasattr(vllm_image, "env"):
        vllm_image = vllm_image.env(
            {
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "VLLM_USE_V1": "1",
                "VLLM_SERVER_DEV_MODE": "1",
                "TORCHINDUCTOR_COMPILE_THREADS": "1",
            }
        )

    _cls_kwargs: dict[str, Any] = {
        "image": vllm_image,
        "gpu": _module_cfg["gpu"],
        "max_containers": DEFAULT_MAX_CONTAINERS,
        "scaledown_window": DEFAULT_SCALEDOWN_WINDOW,
        "timeout": 600,
        "enable_memory_snapshot": True,
        "experimental_options": {"enable_gpu_snapshot": True},
        "volumes": {
            "/root/.cache/huggingface": hf_cache_vol,
            "/artifacts": artifacts_vol,
        },
    }
    _cls_sig = inspect.signature(app.cls)
    if "startup_timeout" in _cls_sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in _cls_sig.parameters.values()
    ):
        _cls_kwargs["startup_timeout"] = 600
    if _module_cfg["secret_name"] and hasattr(modal, "Secret"):
        _cls_kwargs["secrets"] = [modal.Secret.from_name(_module_cfg["secret_name"])]

    _concurrent_dec = (
        modal.concurrent(max_inputs=16)
        if hasattr(modal, "concurrent")
        else (lambda cls: cls)
    )

    @app.cls(**_cls_kwargs)
    @_concurrent_dec
    class VllmStudentServer:
        """Modal GPU Memory Snapshot vLLM V1 server for Qwen3.5-4B + LoRA + XGrammar."""

        _vllm_proc: subprocess.Popen[Any] | None = None
        _served_model: str = _module_cfg["model"]
        _gpu: str = _module_cfg["gpu"]

        @modal.enter(snap=True)
        def snap_enter(self) -> None:
            cfg = resolve_serving_config()
            self._served_model = cfg["model"]
            self._gpu = cfg["gpu"]
            lora_modules = _discover_lora_modules(max_loras=cfg["max_loras"])
            cmd = build_vllm_command(
                model=cfg["model"],
                quantization=cfg["quantization"],
                max_loras=cfg["max_loras"],
                lora_modules=lora_modules or None,
                gpu=cfg["gpu"],
            )
            env = os.environ.copy()
            env.setdefault("VLLM_USE_V1", "1")
            env.setdefault("VLLM_SERVER_DEV_MODE", "1")
            self._vllm_proc = subprocess.Popen(cmd, env=env)
            try:
                _wait_for_vllm_ready(self._vllm_proc)
                # Compile CUDA graph with one minimal warmup request before snapshotting.
                _local_http_request(
                    "POST",
                    "/v1/chat/completions",
                    payload={
                        "model": self._served_model,
                        "messages": [{"role": "user", "content": "ok"}],
                        "max_tokens": 1,
                        "temperature": 0.0,
                    },
                    timeout_sec=60.0,
                )
                _local_http_request("POST", "/sleep?level=1", timeout_sec=30.0)
            except Exception:
                self.shutdown_vllm()
                raise

        @modal.enter()
        def wake_up_enter(self) -> None:
            proc = getattr(self, "_vllm_proc", None)
            if proc is None or proc.poll() is not None:
                rc = None if proc is None else proc.returncode
                raise RuntimeError(
                    f"vllm serve subprocess is not running on snapshot wake-up (returncode={rc})"
                )
            _local_http_request("POST", "/wake_up", timeout_sec=30.0)
            _wait_for_vllm_ready(proc, timeout_sec=60.0)

        @modal.exit()
        def shutdown_vllm(self) -> None:
            proc = getattr(self, "_vllm_proc", None)
            if proc is None:
                return
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
            self._vllm_proc = None

        @modal.asgi_app()
        def serve(self) -> Any:
            def is_alive() -> bool:
                proc = getattr(self, "_vllm_proc", None)
                return proc is not None and proc.poll() is None

            return create_fastapi_app(
                getattr(self, "_served_model", DEFAULT_MODEL),
                gpu=getattr(self, "_gpu", DEFAULT_GPU),
                is_vllm_alive=is_alive,
            )

else:
    app = None
    hf_cache_vol = None
    artifacts_vol = None
    vllm_image = None
    VllmStudentServer = None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Modal vLLM V1 + XGrammar + GPU Snapshot serving spec and CLI."
    )
    parser.add_argument("--model", default=None, help=f"Base model (default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--quantization",
        default=None,
        choices=sorted(SUPPORTED_QUANTIZATIONS),
        help=f"Quantization mode (default: {DEFAULT_QUANTIZATION})",
    )
    parser.add_argument(
        "--max-loras",
        type=int,
        default=DEFAULT_MAX_LORAS,
        help=f"Max concurrent LoRA adapters (default: {DEFAULT_MAX_LORAS})",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        help=f"Modal GPU type (default: {DEFAULT_GPU})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print Modal GPU snapshot & vLLM CLI specification JSON offline without deploying.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        spec = get_serving_spec(
            model=args.model,
            quantization=args.quantization,
            max_loras=args.max_loras,
            gpu=args.gpu,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(json.dumps(spec, indent=2))
        return 0

    if modal is None:
        print(
            "Error: 'modal' (>= 1.6.4) is not installed. Run with --dry-run offline or install serving dependencies.",
            file=sys.stderr,
        )
        return 1

    print(
        "Deploy with `modal deploy serving/modal_vllm.py`. Dry-run spec:\n"
        + json.dumps(spec, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
