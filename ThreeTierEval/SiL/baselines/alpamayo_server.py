"""Alpamayo 1.5 inference server for baselines/alpamayo_agent.py.

Runs in the Alpamayo interpreter (python 3.12 / torch 2.8 / transformers 4.57.1,
``ALPAMAYO_PYTHON``). The CARLA client only ships a py3.7 wheel for 0.9.15 and
the leaderboard runs in the py3.10 ``zhiyuan_b2d`` env, so the model cannot live
in the evaluator process. The agent starts this script as a child (so it sits in
the same mem_guard cgroup) and talks to it over an AF_UNIX
``multiprocessing.connection``. Messages carry only builtin types (bytes, str,
float, nested lists): numpy 2.x pickles do not load under numpy 1.26.

What is upstream, unmodified (imported from ``$ALPAMAYO_ROOT/src``):
  ``helper.create_message`` / ``helper.get_processor`` (prompt, camera labels,
  Qwen3-VL processor at 163840..196608 px) and
  ``Alpamayo1_5.sample_trajectories_from_data_with_vlm_rollout`` (VLM CoC
  rollout + flow-matching action expert). Weights are the full **bf16** release.

What is ours -- VRAM phase swapping (no numerics change):
  bf16 weights are 20.6 GiB; a 24 GB card does not hold them plus CARLA. The
  two halves of the model are never needed at the same time, though:
    * VLM rollout   -- needs the VLM, not the 2.3B diffusion expert;
    * diffusion     -- needs the expert + the VLM's KV cache, not the VLM layers.
  So the expert's parameters live in pinned host RAM during the rollout, and
  for the diffusion phase the last ``K`` LLM decoder layers (enough bytes to
  cover the expert) are dropped from the GPU and the expert is copied in. Both
  sides keep a pinned host copy, so "evict" is free and only the copy-in costs
  PCIe time (~2 x 4.3 GiB per inference). Tensors are bit-identical either way.
  ``ALPAMAYO_SWAP=0`` keeps everything resident (needs ~22 GiB + CARLA).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from multiprocessing.connection import Listener

import numpy as np
import torch


OOM_RETRIES, OOM_WAIT_S = 5, 3
OOM_MARKERS = ("out of memory", "CUSOLVER_STATUS_INTERNAL_ERROR", "CUSOLVER_STATUS_ALLOC_FAILED",
               "CUBLAS_STATUS_ALLOC_FAILED")


def log(msg):
    print(f"[alpamayo-server] {msg}", flush=True)


class PhaseSwapper:
    """Move parameter groups between the GPU and pinned host copies."""

    def __init__(self, expert_params, evict_params):
        # Built while every parameter is still on the host (before .to("cuda")).
        self.expert = [(p, p.data.pin_memory()) for p in expert_params]
        self.evict = [(p, p.data.pin_memory()) for p in evict_params]
        for p, host in self.expert:
            p.data = host                     # free the unpinned original
        self.phase = None

    @staticmethod
    def _to_gpu(group):
        for p, host in group:
            if not p.data.is_cuda:
                p.data = host.to("cuda", non_blocking=True)

    @staticmethod
    def _to_host(group):
        for p, host in group:
            p.data = host                     # drops the GPU tensor; weights are read-only

    def vlm_phase(self):
        if self.phase != "vlm":
            self._to_host(self.expert)
            self._to_gpu(self.evict)
            torch.cuda.synchronize()
            self.phase = "vlm"

    def expert_phase(self):
        if self.phase != "expert":
            self._to_host(self.evict)
            self._to_gpu(self.expert)
            torch.cuda.synchronize()
            self.phase = "expert"


def _nbytes(params):
    return sum(p.numel() * p.element_size() for p in params)


def build(ckpt, attn, swap):
    from alpamayo1_5 import helper
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

    t0 = time.time()
    model = Alpamayo1_5.from_pretrained(ckpt, dtype=torch.bfloat16, attn_implementation=attn)
    model.eval()
    log(f"weights loaded to host in {time.time() - t0:.0f}s")

    # The input embedding table (155697 x 4096 bf16 = 1.19 GiB) is only ever
    # indexed, a few rows per decode step: look it up in host RAM and ship the
    # rows. Bit-identical, and it is the margin that lets CARLA at default
    # quality fit (2026-10-11: OOM by ~0.5 GiB without it).
    emb = model.vlm.model.language_model.embed_tokens
    host_ids = {id(emb.weight)}

    def _host_embedding(ids, _w=emb.weight):
        return torch.nn.functional.embedding(ids.cpu(), _w).to(ids.device, non_blocking=True)

    emb.forward = _host_embedding

    swapper = None
    if swap:
        expert_params = list(model.expert.parameters())
        layers = model.vlm.model.language_model.layers
        need = _nbytes(expert_params)
        evict, k = [], 0
        for layer in reversed(layers):
            if _nbytes(evict) >= need:
                break
            evict += list(layer.parameters())
            k += 1
        expert_ids = {id(p) for p in expert_params}
        swapper = PhaseSwapper(expert_params, evict)
        # Everything except the expert's parameters goes to the GPU now
        # (including the expert's buffers, e.g. rotary inv_freq).
        for name, mod in model.named_modules():
            for pname, p in list(mod._parameters.items()):
                if p is not None and id(p) not in expert_ids | host_ids and not p.is_cuda:
                    p.data = p.data.to("cuda")
            for bname, b in list(mod._buffers.items()):
                if b is not None and not b.is_cuda:
                    mod._buffers[bname] = b.to("cuda")
        swapper.phase = "vlm"
        log(f"phase swap: expert {need / 2**30:.2f} GiB <-> last {k}/{len(layers)} LLM layers "
            f"{_nbytes(evict) / 2**30:.2f} GiB")

        # Swap at the two upstream call sites, without touching upstream code.
        gen = model.vlm.generate

        def generate(*a, **kw):
            swapper.vlm_phase()
            return gen(*a, **kw)

        model.vlm.generate = generate
        samp = model.diffusion.sample

        def sample(*a, **kw):
            swapper.expert_phase()
            return samp(*a, **kw)

        model.diffusion.sample = sample
    else:
        w = emb.weight.data
        model = model.to("cuda")
        emb.weight.data = w                   # keep the table on the host

    processor = helper.get_processor(model.tokenizer)
    torch.cuda.synchronize()
    log(f"ready in {time.time() - t0:.0f}s; GPU allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    return model, processor, swapper


def infer(model, processor, req, cfg):
    from alpamayo1_5 import helper

    n, h, w = req["n_frames"], req["h"], req["w"]
    frames = np.frombuffer(req["frames"], dtype=np.uint8).reshape(n, h, w, 3)
    frames = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).contiguous()   # (N, 3, H, W)
    cam_idx = torch.tensor(req["camera_indices"], dtype=torch.int64)
    messages = helper.create_message(frames=frames, camera_indices=cam_idx,
                                     num_frames_per_camera=n // len(req["camera_indices"]),
                                     nav_text=req.get("nav"))
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False, continue_final_message=True,
        return_dict=True, return_tensors="pt")
    data = helper.to_device({
        "tokenized_data": inputs,
        "ego_history_xyz": torch.tensor(req["hist_xyz"], dtype=torch.float32).view(1, 1, -1, 3),
        "ego_history_rot": torch.tensor(req["hist_rot"], dtype=torch.float32).view(1, 1, -1, 3, 3),
    }, "cuda")
    if "seed" in req:
        torch.manual_seed(req["seed"])
        torch.cuda.manual_seed_all(req["seed"])
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
            data=data, top_p=cfg.top_p, temperature=cfg.temperature, num_traj_samples=1,
            max_generation_length=cfg.max_gen, return_extra=True)
    torch.cuda.synchronize()
    cot = extra.get("cot")
    cot = str(np.asarray(cot).reshape(-1)[0]) if cot is not None else ""
    return {
        "xyz": pred_xyz[0, 0, 0].float().cpu().tolist(),         # (64, 3) ego frame at t0, 10 Hz
        "cot": cot,
        "ms": (time.time() - t0) * 1000.0,
        "n_tokens": int(inputs["input_ids"].shape[1]),
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--attn", default=os.environ.get("ALPAMAYO_ATTN", "flash_attention_2"))
    ap.add_argument("--no-swap", action="store_true")
    ap.add_argument("--top-p", type=float, default=0.98)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-gen", type=int, default=256)
    cfg = ap.parse_args()
    authkey = os.environ.pop("ALPAMAYO_AUTHKEY", "").encode()

    model, processor, _ = build(cfg.ckpt, cfg.attn, swap=not cfg.no_swap)
    if os.path.exists(cfg.socket):
        os.remove(cfg.socket)
    with Listener(cfg.socket, family="AF_UNIX", authkey=authkey or None) as listener:
        log(f"listening on {cfg.socket}")
        while True:
            conn = listener.accept()
            try:
                while True:
                    try:
                        req = conn.recv()
                    except EOFError:
                        break
                    if req.get("cmd") == "ping":
                        conn.send({"ok": True})
                        continue
                    if req.get("cmd") == "quit":
                        conn.send({"ok": True})
                        return
                    try:
                        # A fresh CARLA briefly holds ~1.2 GiB more than steady
                        # state (route 26, 2026-10-12: OOM by 14 MiB); wait it out.
                        for attempt in range(OOM_RETRIES + 1):
                            try:
                                rep = infer(model, processor, req, cfg)
                                break
                            except (torch.OutOfMemoryError, RuntimeError) as exc:
                                # cuSOLVER/cuBLAS report a failed allocation as a
                                # plain RuntimeError (route 54, 2026-10-13).
                                if attempt == OOM_RETRIES or not (
                                        isinstance(exc, torch.OutOfMemoryError)
                                        or any(k in str(exc) for k in OOM_MARKERS)):
                                    raise
                                torch.cuda.empty_cache()
                                log(f"CUDA OOM ({type(exc).__name__}), retry {attempt + 1}/{OOM_RETRIES} in {OOM_WAIT_S}s")
                                time.sleep(OOM_WAIT_S)
                        conn.send(rep)
                    except Exception as exc:                     # report, keep serving
                        traceback.print_exc()
                        conn.send({"error": f"{type(exc).__name__}: {exc}"})
            finally:
                conn.close()


if __name__ == "__main__":
    sys.exit(main())
