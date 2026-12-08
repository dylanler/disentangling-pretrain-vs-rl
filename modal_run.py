"""Ephemeral Modal GPU runner for white-box BPB and black-box multi-temperature sampling.

Usage:
    modal run modal_run.py

Runs all 13 paired Base -> SFT -> RL/Reasoning checkpoints across 5 families
in parallel on Modal A100-40GB GPUs, saves raw JSON outputs to results/raw/,
and exits cleanly (scale-to-zero, zero persistent deployments).
"""

import json
import os
import time
from pathlib import Path

import modal

app = modal.App("disentangling-pretrain-vs-rl")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "transformers>=4.49.0",
        "accelerate>=0.34.0",
        "safetensors>=0.4.5",
        "sentencepiece>=0.2.0",
        "numpy>=1.26.0",
    )
)

TAU_GRID = [0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5]
TEMPERATURES = [0.4, 0.8, 1.2, 1.6]
SAMPLES_PER_PROMPT = 16
MAX_NEW_TOKENS = 12


@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=1800,
    max_containers=5,
)
def evaluate_model_on_gpu(model_spec: dict, corpus_data: dict) -> dict:
    import math
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    model_id = model_spec["model_id"]
    print(f"[{model_id}] Loading tokenizer & model...")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=False,
    )
    model.eval()
    device = next(model.parameters()).device
    load_sec = time.time() - t0
    print(f"[{model_id}] Loaded in {load_sec:.1f}s on {device}")

    # =========================================================================
    # PART 1: EXACT WHITE-BOX GROUND-TRUTH BPB & DIAGNOSTICS (200 passages)
    # =========================================================================
    t_wb = time.time()
    passages = corpus_data["passages"]

    total_bytes = 0
    total_tokens = 0
    total_nll_bits = 0.0
    total_entropy_bits = 0.0
    total_top1_hits = 0
    total_top1_prob = 0.0
    tau_nll_bits = {tau: 0.0 for tau in TAU_GRID}

    domain_stats = {}
    passage_bpbs = []

    inv_ln2 = 1.0 / math.log(2.0)

    with torch.inference_mode():
        for p in passages:
            text = p["text"]
            n_bytes = len(text.encode("utf-8"))
            dom = p["domain"]
            if dom not in domain_stats:
                domain_stats[dom] = {"bytes": 0, "tokens": 0, "nll_bits": 0.0, "entropy_bits": 0.0}

            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] < 2:
                continue

            outputs = model(input_ids=input_ids)
            # Shift logits/labels for next-token prediction
            logits = outputs.logits[0, :-1, :].float()  # [T-1, V]
            targets = input_ids[0, 1:]  # [T-1]
            n_tok = int(targets.shape[0])

            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()

            # Exact NLL in bits
            target_logp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            nll_bits = float((-target_logp.sum() * inv_ln2).item())

            # Exact next-token Shannon entropy in bits
            ent_bits = float((-(probs * log_probs).sum(dim=-1).sum() * inv_ln2).item())

            # Top-1 accuracy & mean top-1 probability (white-box diagnostic)
            top1_vals, top1_idx = probs.max(dim=-1)
            top1_hits = int((top1_idx == targets).sum().item())
            top1_prob_sum = float(top1_vals.sum().item())

            # Temperature-calibrated NLL across TAU_GRID (white-box sharpening diagnostic)
            for tau in TAU_GRID:
                if tau == 1.0:
                    tau_nll_bits[tau] += nll_bits
                else:
                    lp_tau = F.log_softmax(logits / tau, dim=-1)
                    t_lp = lp_tau.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                    tau_nll_bits[tau] += float((-t_lp.sum() * inv_ln2).item())

            total_bytes += n_bytes
            total_tokens += n_tok
            total_nll_bits += nll_bits
            total_entropy_bits += ent_bits
            total_top1_hits += top1_hits
            total_top1_prob += top1_prob_sum

            domain_stats[dom]["bytes"] += n_bytes
            domain_stats[dom]["tokens"] += n_tok
            domain_stats[dom]["nll_bits"] += nll_bits
            domain_stats[dom]["entropy_bits"] += ent_bits

            passage_bpbs.append(
                {
                    "passage_id": p["id"],
                    "domain": dom,
                    "n_bytes": n_bytes,
                    "n_tokens": n_tok,
                    "bpb": nll_bits / n_bytes,
                    "entropy_per_token": ent_bits / n_tok,
                }
            )

    served_bpb = total_nll_bits / total_bytes
    tau_bpb_curve = {str(tau): tau_nll_bits[tau] / total_bytes for tau in TAU_GRID}
    best_tau = min(TAU_GRID, key=lambda t: tau_nll_bits[t])
    temp_cal_bpb = tau_nll_bits[best_tau] / total_bytes

    domain_bpb = {
        dom: {
            "bpb": st["nll_bits"] / st["bytes"],
            "entropy_per_token": st["entropy_bits"] / st["tokens"],
            "bytes": st["bytes"],
            "tokens": st["tokens"],
        }
        for dom, st in domain_stats.items()
    }

    wb_sec = time.time() - t_wb
    print(
        f"[{model_id}] White-box done in {wb_sec:.1f}s | "
        f"BPB={served_bpb:.4f}, H={total_entropy_bits/total_tokens:.3f} bits/tok, "
        f"best_tau={best_tau:.2f} (cal_BPB={temp_cal_bpb:.4f})"
    )

    # =========================================================================
    # PART 2: STRICTLY BLACK-BOX MULTI-TEMPERATURE SAMPLING (60 probes x 4 T x 16)
    # =========================================================================
    t_bb = time.time()
    probes = corpus_data["probes"]
    tokenizer.padding_side = "left"

    # Build expanded prompt list (60 probes * 16 samples = 960 sequences per T)
    # Process in micro-batches of 160 (10 probes * 16 samples)
    probes_per_batch = 10
    blackbox_samples = {}  # str(T) -> list of {probe_id, domain, target_word, completions: [str x 16]}

    for t_idx, temp in enumerate(TEMPERATURES):
        torch.manual_seed(1000 + t_idx * 17)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(1000 + t_idx * 17)

        t_results = []
        for start in range(0, len(probes), probes_per_batch):
            batch_probes = probes[start : start + probes_per_batch]
            expanded_prefixes = []
            for pr in batch_probes:
                expanded_prefixes.extend([pr["prefix"]] * SAMPLES_PER_PROMPT)

            enc = tokenizer(
                expanded_prefixes,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)
            prompt_len = enc["input_ids"].shape[1]

            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=True,
                    temperature=float(temp),
                    top_p=1.0,
                    top_k=0,
                    repetition_penalty=1.0,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )

            new_tokens = gen[:, prompt_len:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

            for i, pr in enumerate(batch_probes):
                comps = decoded[i * SAMPLES_PER_PROMPT : (i + 1) * SAMPLES_PER_PROMPT]
                t_results.append(
                    {
                        "probe_id": pr["probe_id"],
                        "domain": pr["domain"],
                        "target_word": pr["target_word"],
                        "completions": comps,
                    }
                )

        blackbox_samples[str(temp)] = t_results

    bb_sec = time.time() - t_bb
    print(f"[{model_id}] Black-box sampling done in {bb_sec:.1f}s (total {time.time() - t0:.1f}s)")

    return {
        "model_spec": model_spec,
        "timing_sec": {
            "load": round(load_sec, 2),
            "whitebox": round(wb_sec, 2),
            "blackbox": round(bb_sec, 2),
            "total": round(time.time() - t0, 2),
        },
        "whitebox": {
            "served_bpb": served_bpb,
            "temp_calibrated_bpb": temp_cal_bpb,
            "oracle_best_tau": best_tau,
            "tau_bpb_curve": tau_bpb_curve,
            "mean_entropy_bits_per_token": total_entropy_bits / total_tokens,
            "mean_entropy_bits_per_byte": total_entropy_bits / total_bytes,
            "mean_top1_acc": total_top1_hits / total_tokens,
            "mean_top1_prob": total_top1_prob / total_tokens,
            "total_bytes": total_bytes,
            "total_tokens": total_tokens,
            "bytes_per_token": total_bytes / total_tokens,
            "domain_bpb": domain_bpb,
            "passage_bpbs": passage_bpbs,
        },
        "blackbox_samples": blackbox_samples,
    }


@app.local_entrypoint()
def main(only: str = ""):
    from src.models import get_model_dicts

    repo_root = Path(__file__).parent
    corpus_path = repo_root / "src" / "corpus_data.json"
    corpus_data = json.loads(corpus_path.read_text(encoding="utf-8"))

    models = get_model_dicts()
    if only:
        wanted = {s.strip() for s in only.split(",") if s.strip()}
        models = [m for m in models if m["short_name"] in wanted or m["model_id"] in wanted]

    raw_dir = repo_root / "results" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Skip already completed models so reruns are idempotent
    pending = []
    for m in models:
        out_file = raw_dir / f"{m['short_name']}.json"
        if out_file.exists():
            print(f"Skipping already completed: {m['short_name']}")
        else:
            pending.append(m)

    if not pending:
        print("All models already evaluated!")
        return

    print(f"Launching {len(pending)} models on Modal A100-40GB (up to 5 in parallel)...")
    t_start = time.time()

    results_iter = evaluate_model_on_gpu.map(
        pending,
        [corpus_data] * len(pending),
        return_exceptions=True,
    )

    succeeded = 0
    failed = []
    for m, res in zip(pending, results_iter):
        if isinstance(res, Exception):
            print(f"FAILED {m['short_name']}: {res}")
            failed.append((m["short_name"], str(res)))
        else:
            out_file = raw_dir / f"{m['short_name']}.json"
            out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            wb = res["whitebox"]
            print(
                f"SAVED {m['short_name']:24s} | BPB={wb['served_bpb']:.4f} | "
                f"H={wb['mean_entropy_bits_per_token']:.3f} | "
                f"tau*={wb['oracle_best_tau']:.2f} (cal={wb['temp_calibrated_bpb']:.4f}) | "
                f"{res['timing_sec']['total']:.1f}s"
            )
            succeeded += 1

    print(f"\nCompleted {succeeded}/{len(pending)} models in {time.time() - t_start:.1f}s.")
    if failed:
        print("Failures:", failed)
