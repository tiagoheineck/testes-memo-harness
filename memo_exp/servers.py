"""Sobe e derruba os servidores locais (vLLM na GPU, llama.cpp na CPU)."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .config import Config


class ManagedServer:
    def __init__(self, name: str, cmd: list[str], port: int, log_path: Path, host: str = "127.0.0.1",
                 env: dict | None = None):
        self.name, self.cmd, self.port, self.host = name, cmd, port, host
        self.log_path = log_path
        # reduz fragmentação quando dois servidores dividem a mesma GPU
        self.env = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", **os.environ, **(env or {})}
        self.proc: subprocess.Popen | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def start(self, timeout_s: int = 900) -> "ManagedServer":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "a", encoding="utf-8")
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(self.cmd)}\n")
        log.flush()
        self.proc = subprocess.Popen(self.cmd, stdout=log, stderr=subprocess.STDOUT, env=self.env,
                                     start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.name} terminou ao iniciar (código {self.proc.returncode}). "
                                   f"Veja {self.log_path}\n{self.log_tail()}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/models", timeout=5) as r:
                    if r.status == 200:
                        print(f"[servidor] {self.name} pronto em {self.base_url} ({time.time() - t0:.0f}s)")
                        return self
            except Exception:  # noqa: BLE001
                pass
            time.sleep(5)
        self.stop()
        raise TimeoutError(f"{self.name} não respondeu em {timeout_s}s. Veja {self.log_path}")

    def log_tail(self, n: int = 15) -> str:
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        keep = [l for l in lines if any(k in l for k in ("Error", "error", "ValueError", "memory", "CUDA", "Exception"))]
        return "\n".join((keep or lines)[-n:])

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=60)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    pass
        self.proc = None
        time.sleep(3)  # deixa a VRAM ser liberada antes do próximo servidor

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()


def gpu_memory_report() -> list[dict]:
    """Uso atual da GPU por processo (nvidia-smi). Lista vazia se não disponível."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
    except Exception:  # noqa: BLE001
        return []
    rows = []
    for line in out.strip().splitlines():
        idx, used, total = [x.strip() for x in line.split(",")]
        rows.append({"gpu": int(idx), "used_mib": int(used), "total_mib": int(total)})
    return rows


def vllm_server(cfg: Config, name: str, model_path: Path, port: int, served_name: str, max_model_len: int,
                gpu_util: float, kv_cache_dtype: str | None = None, extra: list[str] | None = None,
                max_num_seqs: int | None = None) -> ManagedServer:
    s = cfg.servers
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
           "--host", s["host"], "--port", str(port), "--model", str(model_path),
           "--served-model-name", served_name, "--max-model-len", str(max_model_len),
           "--gpu-memory-utilization", str(gpu_util), "--seed", str(cfg.seed)]
    if max_num_seqs:
        # o padrão (256) reserva memória de aquecimento que não usamos: a concorrência aqui é bem menor
        cmd += ["--max-num-seqs", str(max_num_seqs)]
    if kv_cache_dtype:
        cmd += ["--kv-cache-dtype", kv_cache_dtype]
    cmd += list(s.get("vllm_extra_args", [])) + list(extra or [])
    return ManagedServer(name, cmd, port, cfg.logs_dir / f"{name}.log", host=s["host"])


def llamacpp_server(cfg: Config, name: str, gguf_path: Path, port: int, ctx: int) -> ManagedServer:
    m = cfg.raw["memory_server"]
    binary = cfg.llamacpp_binary
    par = int(m["llamacpp_parallel"])
    cmd = [str(binary), "-m", str(gguf_path), "--host", cfg.servers["host"], "--port", str(port),
           "-c", str(ctx * par), "-np", str(par), "-t", str(m["llamacpp_threads"]), "--seed", str(cfg.seed)]
    return ManagedServer(name, cmd, port, cfg.logs_dir / f"{name}.log", host=cfg.servers["host"])


def executive_server(cfg: Config, executive: str, budget: int) -> ManagedServer:
    ex = cfg.executive(executive)
    return vllm_server(cfg, f"lm_{executive}_ctx{budget}", cfg.local_model_path(ex["checkpoint"]),
                       cfg.servers["lm_port"], f"exec_{executive}", budget, ex["lm_gpu_util"],
                       ex.get("kv_cache_dtype"), max_num_seqs=2 * int(cfg.raw["concurrency"]["questions"]))


def memory_server(cfg: Config, bench: str, backend: str) -> ManagedServer:
    hf_id = cfg.benchmarks[bench]["memory_model"]
    m = cfg.raw["memory_server"]
    if backend == "llamacpp":
        gguf = cfg.gguf_dir / f"{hf_id.replace('/', '__')}.gguf"
        return llamacpp_server(cfg, f"sm_{bench}_cpu", gguf, cfg.servers["sm_port"], int(m["max_model_len"]))
    return vllm_server(cfg, f"sm_{bench}", cfg.local_model_path(hf_id), cfg.servers["sm_port"], f"memory_{bench}",
                       int(m["max_model_len"]), float(m["gpu_util"]), extra=["--dtype", "bfloat16", "--enforce-eager"],
                       max_num_seqs=2 * int(cfg.raw["concurrency"]["sm_requests"]))


def judge_server(cfg: Config) -> ManagedServer:
    j = cfg.raw["judge"]
    return vllm_server(cfg, "judge", cfg.local_model_path(j["model"]), cfg.servers["judge_port"], "judge",
                       int(j["max_model_len"]), float(j["gpu_util"]), max_num_seqs=2 * int(j["concurrency"]))
