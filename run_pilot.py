#!/usr/bin/env python3
"""Lynx-inspired, single-request cache-precision pilot. No network simulation."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import socket
import subprocess
import time

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from codec import encode_cache, decode_cache, summarize_cache

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
LENGTHS = (4, 8, 16, 32)
_forward_events = None
_forward_logits = None


def dump(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def append(path, value):
    with open(path, "a") as f:
        f.write(json.dumps(value, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def sync():
    torch.cuda.synchronize()


def timed(fn):
    """Completion latency: synchronize before and after every measured phase."""
    sync()
    start = time.perf_counter()
    value = fn()
    sync()
    return value, (time.perf_counter() - start) * 1000


def timed_model(fn):
    """Wall completion plus summed CUDA-event spans of model forwards only."""
    global _forward_events, _forward_logits
    assert _forward_events is None
    _forward_events = []
    _forward_logits = []
    try:
        value, wall_ms = timed(fn)
        gpu_ms = sum(start.elapsed_time(end) for start, end in _forward_events)
        # Numerical validity is checked AFTER the measured interval. Retain only
        # logits, not entire model outputs; maximum extra storage is ~10 MiB.
        for i, logits in enumerate(_forward_logits):
            ensure_finite(logits, f"forward {i} logits")
        return value, wall_ms, gpu_ms
    finally:
        _forward_events = None
        _forward_logits = None


def ensure_finite(tensor, label):
    if not bool(torch.isfinite(tensor).all().item()):
        count = int((~torch.isfinite(tensor)).sum().item())
        raise RuntimeError(f"Numerical validity failure: {label}: {count} nonfinite values")


def ensure_cache_finite(cache, label):
    entries = legacy(cache) if isinstance(cache, DynamicCache) else cache
    for i, (key, value) in enumerate(entries):
        ensure_finite(key, f"{label} layer {i} key")
        ensure_finite(value, f"{label} layer {i} value")


def legacy(cache):
    return cache.to_legacy_cache()


def branch(base):
    # DynamicCache is mutable. Never give it the immutable base tensors directly.
    copies = tuple((k.clone(), v.clone()) for k, v in base)
    return DynamicCache.from_legacy_cache(copies)


def forward(model, tokens, cache, all_logits=False):
    if _forward_events is not None:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
    result = model(input_ids=tokens, past_key_values=cache, use_cache=True,
                   logits_to_keep=0 if all_logits else 1, return_dict=True)
    if _forward_events is not None:
        end.record()
        _forward_events.append((start, end))
        _forward_logits.append(result.logits)
    return result


def greedy(model, cache, first_input, count):
    tokens = []
    pending = first_input
    for _ in range(count):
        out = forward(model, pending, cache)
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(int(token.item()))
        pending = token
    # Cache ends before the last emitted token; caller must feed that token next.
    return tokens


def verify(model, cache, last_prompt, draft):
    # Row 0 predicts d1; row m-1 predicts dm. The input has m positions.
    inputs = torch.tensor([[last_prompt] + draft[:-1]], device="cuda")
    out = forward(model, inputs, cache, all_logits=True)
    predictions = out.logits[0].argmax(-1).tolist()
    accepted = 0
    for proposed, expected in zip(draft, predictions):
        if proposed != expected:
            break
        accepted += 1
    return accepted, predictions


def complete(model, cache, draft, accepted, predictions, base_length, total=32):
    if accepted < len(draft):
        # Keep only target-computed states for the last prompt and accepted draft.
        _, crop_ms = timed(lambda: cache.crop(base_length + 1 + accepted))
        output = draft[:accepted] + [predictions[accepted]]
        corrected = predictions[accepted]
    else:
        crop_ms = 0.0
        output = list(draft)
        corrected = None
    count = total - len(output)
    if count:
        pending = torch.tensor([[output[-1]]], device="cuda")
        more, continue_ms, continue_gpu_ms = timed_model(lambda: greedy(model, cache, pending, count))
        output.extend(more)
    else:
        continue_ms = 0.0
        continue_gpu_ms = 0.0
    return output, crop_ms, continue_ms, corrected, continue_gpu_ms


def make_samples(tokenizer):
    """Eight fixed synthetic documents; no benchmark/task-quality claim."""
    tasks = [
        ("network", "Summarize the latency and reliability tradeoffs in this network deployment."),
        ("library", "Explain how the library should prioritize its catalog migration work."),
        ("observatory", "Summarize the observations and identify the main scheduling constraints."),
        ("warehouse", "Recommend an inventory plan using the trends described in the records."),
        ("compiler", "Explain the compiler changes and their likely performance tradeoffs."),
        ("garden", "Summarize the garden experiments and suggest a careful next comparison."),
        ("transport", "Compare the transport alternatives using the recorded constraints."),
        ("water", "Summarize the water monitoring report and identify the maintenance priorities."),
    ]
    samples = []
    system = "You are a helpful assistant. Base your answer on the supplied synthetic report."
    for i, (topic, question) in enumerate(tasks):
        rng = random.Random(20261027 + i)
        marker = "DOCUMENT_MARKER_51927"
        rendered = tokenizer.apply_chat_template([
            {"role": "system", "content": system},
            {"role": "user", "content": marker}], tokenize=False, add_generation_prompt=True)
        head, tail = rendered.split(marker)
        records = []
        for j in range(160):
            records.append(
                f"Record {j+1}: The {topic} team at site {chr(65+j%6)} recorded "
                f"{rng.randint(12,95)} units in period {j%12+1}. "
                f"The review assigned {rng.choice(['high','medium','low'])} priority to "
                f"{rng.choice(['maintenance','capacity','accuracy','delivery','coordination'])}. "
                f"Staff noted that {rng.choice(['demand varied across the day','backup equipment remained available','the new procedure required extra training','measurement conditions changed between sites'])}.\n")
        document = "Synthetic report (all names, events, and numbers are invented).\n" + "".join(records)
        head_ids = tokenizer.encode(head, add_special_tokens=False)
        end_ids = tokenizer.encode("\n\nTask: " + question + " Write a detailed answer in English." + tail,
                                   add_special_tokens=False)
        body_ids = tokenizer.encode(document, add_special_tokens=False)
        budget = 2048 - len(head_ids) - len(end_ids)
        ids = head_ids + body_ids[:budget] + end_ids
        assert len(ids) == 2048
        actual_text = tokenizer.decode(ids, skip_special_tokens=False,
                                       clean_up_tokenization_spaces=False)
        samples.append({"sample_id": f"synthetic-{i+1:02d}", "synthetic": True,
                        "seed": 20261027+i, "topic": topic, "question": question,
                        "prompt_text": actual_text, "input_ids": ids,
                        "actual_length": len(ids),
                        "token_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()})
    return samples


def cache_error(original, reconstructed):
    squared = norm = 0.0
    max_error = 0.0
    for a_pair, b_pair in zip(original, reconstructed):
        for a, b in zip(a_pair, b_pair):
            delta = a.float() - b.float()
            squared += delta.square().sum().item()
            norm += a.float().square().sum().item()
            max_error = max(max_error, delta.abs().max().item())
    return {"relative_squared_error": squared / max(norm, 1e-30),
            "max_absolute_error": max_error}


def prepare(model, ids):
    torch.cuda.reset_peak_memory_stats()
    prompt = torch.tensor([ids], device="cuda")
    out, prefill_ms = timed(lambda: model(input_ids=prompt[:, :-1], use_cache=True,
                                         logits_to_keep=1, return_dict=True))
    original = legacy(out.past_key_values)
    ensure_finite(out.logits, "original prefill logits")
    ensure_cache_finite(original, "original prefill cache")
    encoded, encode_ms = timed(lambda: encode_cache(original))
    coarse, coarse_ms = timed(lambda: decode_cache(encoded, full=False))
    target, target_ms = timed(lambda: decode_cache(encoded, full=True))
    for pair in encoded:
        for entry in pair:
            for field in ("gamma_min", "gamma_scale", "mu", "sigma"):
                ensure_finite(getattr(entry, field), f"encoded {field}")
    ensure_cache_finite(coarse, "reconstructed anchor")
    ensure_cache_finite(target, "reconstructed target")
    info = {"prompt_length": len(ids), "prefill_cached_tokens": len(ids)-1,
            "prefill_ms": prefill_ms, "quantization_ms": encode_ms,
            "anchor_dequantization_ms": coarse_ms, "target_dequantization_ms": target_ms,
            "encoding": summarize_cache(encoded),
            "anchor_error": cache_error(original, coarse),
            "target_error": cache_error(original, target),
            "preprocessing_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}
    # Base tensors will not be supplied to a mutating cache.
    return coarse, target, prompt[:, -1:], info


def run_case(model, coarse, target, last, m, reference=None):
    torch.cuda.reset_peak_memory_stats()
    draft_cache, draft_copy = timed(lambda: branch(coarse))
    draft, draft_ms, draft_gpu_ms = timed_model(lambda: greedy(model, draft_cache, last, m))
    ensure_cache_finite(draft_cache, "draft phase")
    del draft_cache
    target_cache, target_copy = timed(lambda: branch(target))
    (accepted, predictions), verify_ms, verify_gpu_ms = timed_model(lambda: verify(model, target_cache, int(last.item()), draft))
    output, crop_ms, continue_ms, corrected, continue_gpu_ms = complete(
        model, target_cache, draft, accepted, predictions, target[0][0].shape[-2])
    ensure_cache_finite(target_cache, "verified/continued target phase")
    peak = torch.cuda.max_memory_allocated() / 2**20
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20
    del target_cache
    result = {"draft_length": m, "accepted_prefix": accepted, "all_accepted": accepted == m,
              "draft_tokens": draft, "target_predictions": predictions,
              "final_tokens": output, "first_correction_token": corrected,
              "draft_compute_ms": draft_ms, "verification_ms": verify_ms,
              "draft_model_gpu_ms": draft_gpu_ms, "verification_model_gpu_ms": verify_gpu_ms,
              "target_continue_model_gpu_ms": continue_gpu_ms,
              "cache_crop_ms": crop_ms, "target_continue_ms": continue_ms,
              "verify_and_correct_ms": verify_ms + crop_ms + continue_ms,
              "draft_cache_copy_ms": draft_copy, "target_cache_copy_ms": target_copy,
              "peak_allocated_mib": peak, "peak_reserved_mib": peak_reserved}
    if reference is not None:
        result["final_match"] = output == reference
        result["first_final_mismatch"] = next((i for i, (a,b) in enumerate(zip(output, reference)) if a != b), None)
    return result


def short_checks(model, tokenizer, outdir):
    texts = ["Explain why a network queue can increase latency in two sentences.",
             "A box contains seven red balls and five blue balls. Explain how many balls it contains."]
    rows = []
    for i, text in enumerate(texts):
        ids = tokenizer.apply_chat_template([{"role":"user", "content":text}],
                                             tokenize=True, add_generation_prompt=True)
        coarse, target, last, prep = prepare(model, ids)
        cache, _ = timed(lambda: branch(target))
        reference, _, _ = timed_model(lambda: greedy(model, cache, last, 32))
        del cache
        for m in LENGTHS:
            control = run_case(model, target, target, last, m, reference)
            control.update(sample_id=f"short-{i+1}", mode="identical_target_control")
            append(outdir / "correctness.jsonl", control)
            assert control["accepted_prefix"] == m and control["final_match"], control
            pilot = run_case(model, coarse, target, last, m, reference)
            pilot.update(sample_id=f"short-{i+1}", mode="anchor_draft")
            append(outdir / "correctness.jsonl", pilot)
            assert pilot["final_match"], pilot
        rows.append({"sample_id":f"short-{i+1}", "input_ids":ids, "prompt":text,
                     "preprocessing":prep, "reference_tokens":reference})
        print(f"SHORT_CHECK_PASS sample={i+1} all four lengths, control and anchor", flush=True)
    dump(outdir / "short-samples.json", rows)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=MODEL)
    parser.add_argument("--output", default="results")
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / "measurements.jsonl").exists():
        raise RuntimeError("Use a new output directory; refusing to overwrite measurements")
    torch.set_num_threads(2)
    torch.manual_seed(20261027)
    random.seed(20261027)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, revision=REVISION,
        torch_dtype=torch.float16, attn_implementation="sdpa").to("cuda").eval()
    assert next(model.parameters()).dtype == torch.float16
    assert torch.cuda.device_count() == 1
    for name, parameter in model.named_parameters():
        ensure_finite(parameter, f"model parameter {name}")
    environment = {"timestamp_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
        "hostname":socket.gethostname(), "slurm_job_id":os.environ.get("SLURM_JOB_ID"),
        "python":platform.python_version(), "model":MODEL, "model_revision":REVISION,
        "device":torch.cuda.get_device_name(), "capability":torch.cuda.get_device_capability(),
        "cuda":torch.version.cuda, "dtype":"float16", "attention":"sdpa, explicit MATH backend",
        "versions":{k:importlib.metadata.version(k) for k in
                    ["torch","transformers","huggingface-hub","safetensors","tokenizers"]},
        "output_tokens":32, "draft_lengths":LENGTHS, "seed":20261027,
        "eos_policy":"fixed 32 tokens; EOS does not stop generation",
        "timing":"perf_counter wall completion time, GPU synchronized before/after phases; excludes cache copies from model phases; *_model_gpu_ms sums CUDA-event spans of model forwards, excluding greedy argmax and host token handling",
        "memory_scope":"per-cell allocated peak includes model weights and base caches, draft/verification/continuation; preprocessing peak recorded separately; reserved peak includes allocator history",
        "numerical_gate":"all parameters, original/reconstructed KV, codec metadata, every forward logits and phase-end KV must be finite; checks occur outside timing; forward logits retained through phase (~10 MiB max extra) to validate after synchronized timing",
        "timing_repetitions_per_cell":1,
        "target_serial":"one independent 32-token baseline per sample, reused across its four draft lengths"}
    environment["nvidia_smi"] = subprocess.check_output([
        "nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],text=True).strip()
    dump(outdir / "environment.json", environment)
    subprocess.run([os.sys.executable,"-m","pip","freeze"], stdout=open(outdir / "requirements.freeze.txt","w"),check=True)
    # General warmup followed by the requested short correctness gates.
    warm = torch.tensor([[1,2,3,4,5,6,7,8]], device="cuda")
    for _ in range(3):
        model(input_ids=warm, use_cache=True, logits_to_keep=1)
    sync()
    short_checks(model, tokenizer, outdir)
    dump(outdir / "correctness-gate.json", {"passed":True,"short_samples":2,
        "lengths":LENGTHS,"short_anchor_cases":8,"short_identical_target_controls":8})
    if args.checks_only:
        return
    samples = make_samples(tokenizer)
    dump(Path("data") / "samples.json", samples)
    for sample in samples:
        sid = sample["sample_id"]
        coarse, target, last, prep = prepare(model, sample["input_ids"])
        prep["sample_id"] = sid
        append(outdir / "preprocessing.jsonl", prep)
        # Warm every draft shape at the actual context length. Results excluded.
        for m in LENGTHS:
            warmed = run_case(model, coarse, target, last, m)
            del warmed
        cache, serial_copy_ms = timed(lambda: branch(target))
        reference, serial_ms, serial_gpu_ms = timed_model(lambda: greedy(model, cache, last, 32))
        del cache
        append(outdir / "baselines.jsonl", {"sample_id":sid,"tokens":reference,
            "text":tokenizer.decode(reference),"target_serial_ms":serial_ms,
            "target_serial_model_gpu_ms":serial_gpu_ms,
            "target_serial_cache_copy_ms":serial_copy_ms})
        # Check all four lengths with identical precision at the full prompt length.
        for m in LENGTHS:
            control = run_case(model, target, target, last, m, reference)
            control.update(sample_id=sid,mode="identical_target_control")
            append(outdir / "controls.jsonl", control)
            assert control["all_accepted"] and control["final_match"], control
        # Rotate measured shape order by sample to reduce fixed order bias.
        rotation = int(sid[-2:]) % 4
        order = LENGTHS[rotation:] + LENGTHS[:rotation]
        versions = tuple((k._version,v._version) for k,v in target + coarse)
        for m in order:
            row = run_case(model, coarse, target, last, m, reference)
            row.update(sample_id=sid,prompt_length=len(sample["input_ids"]),
                       target_serial_ms=serial_ms,target_serial_cache_copy_ms=serial_copy_ms,
                       target_serial_model_gpu_ms=serial_gpu_ms,
                       synthetic=True, target_baseline_id=sid)
            append(outdir / "measurements.jsonl", row)
            print(f"RESULT sample={sid} m={m} accepted={row['accepted_prefix']} "
                  f"match={row['final_match']} draft_ms={row['draft_compute_ms']:.2f} "
                  f"verify_ms={row['verification_ms']:.2f} "
                  f"verify_complete_ms={row['verify_and_correct_ms']:.2f} serial_ms={serial_ms:.2f}",flush=True)
            assert row["final_match"], f"Output mismatch; inspect raw row before discussing timing: {row}"
        assert versions == tuple((k._version,v._version) for k,v in target + coarse)
        del coarse, target, last
        print(f"SAMPLE_COMPLETE {sid}", flush=True)
    dump(outdir / "completion.json", {"passed":True,"main_cells":32,
        "main_target_controls":32,"final_tokens_per_cell":32,
        "note":"Stopped after the requested minimum experiment; no network measurements."})
    print("PILOT_COMPLETE all 32 cells match their reconstructed target baseline",flush=True)


if __name__ == "__main__":
    with sdpa_kernel(SDPBackend.MATH):
        main()
