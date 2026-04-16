#!/usr/bin/env python3
"""Dr.GRPO v5 — pure accuracy, difficulty-weighted (v4 base + new advantages).

Pipeline: rollouts stream into a queue as they finish,
          training processes bucketed micro-batches on GPU 0.

GPU 0: MXFP4 training model + attention LoRA (training only)
GPUs 1-3: vLLM servers for rollouts (3 servers, round-robin samples)
"""

# Fix transformers >=4.56
import transformers.configuration_utils as _tcc
_orig = _tcc.PretrainedConfig.to_dict
def _fix(self):
    if hasattr(self, "quantization_config") and self.quantization_config is None:
        delattr(self, "quantization_config")
    return _orig(self)
_tcc.PretrainedConfig.to_dict = _fix

import os, sys, time, json, random, math, hashlib, functools, threading, queue
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

# SM120 (Blackwell) grouped_gemm fix — num_stages=1 + sync before kernel launch
# Known bugs: Unsloth #3921, CUTLASS #3096, FlashInfer #2723
import torch as _torch_check
if _torch_check.cuda.is_available() and _torch_check.cuda.get_device_capability()[0] >= 12:
    try:
        import grouped_gemm.interface as _ggi
        _orig_fwd = _ggi.grouped_gemm_forward
        _orig_dX = _ggi.grouped_gemm_dX
        _orig_dW = _ggi.grouped_gemm_dW
        def _safe_fwd(*a, **kw):
            kw['num_stages'] = min(kw.get('num_stages', 3), 1)
            _torch_check.cuda.synchronize()
            return _orig_fwd(*a, **kw)
        def _safe_dX(*a, **kw):
            kw['num_stages'] = min(kw.get('num_stages', 3), 1)
            _torch_check.cuda.synchronize()
            return _orig_dX(*a, **kw)
        def _safe_dW(*a, **kw):
            kw['num_stages'] = min(kw.get('num_stages', 3), 1)
            _torch_check.cuda.synchronize()
            return _orig_dW(*a, **kw)
        _ggi.grouped_gemm_forward = _safe_fwd
        _ggi.grouped_gemm_dX = _safe_dX
        _ggi.grouped_gemm_dW = _safe_dW
        print("[SM120-FIX] Patched grouped_gemm: num_stages=1 + sync")
    except ImportError:
        pass
    # Clear stale Triton cache
    import shutil as _shutil_fix
    _triton_cache = os.path.expanduser("~/.triton/cache")
    if os.path.exists(_triton_cache):
        _shutil_fix.rmtree(_triton_cache)
        print(f"[SM120-FIX] Cleared Triton cache")

import torch
import torch.nn.functional as F

print = functools.partial(print, flush=True)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Liger fused CE module-level handles, set in main() after model load
_decoder = None
_lm_head_w = None
_liger_ce = None

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
from harness import CFG, AIMO3Solver

# ═══════════════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════════════
MODEL = os.environ.get("MODEL", os.path.join(PROJECT_ROOT, "models/base"))
DATA_FILE = os.environ.get("DATA_FILE", os.path.join(PROJECT_ROOT, "data/problems.jsonl"))
EVAL_FILE = os.environ.get("EVAL_FILE", os.path.join(PROJECT_ROOT, "data/eval_problems.jsonl"))
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", os.path.join(PROJECT_ROOT, "output"))
RANK = int(os.environ.get("RANK", "64"))
ALPHA = int(os.environ.get("ALPHA", "64"))
LR = float(os.environ.get("LR", "6e-6"))
K = int(os.environ.get("K", "8"))           # samples per problem
N_PROBLEMS = int(os.environ.get("N_PROBLEMS", "10"))  # problems per optimizer step
MAX_STEPS = int(os.environ.get("MAX_STEPS", "200"))
WARMUP = int(os.environ.get("WARMUP", "5"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "52000"))
MAX_SEQ = int(os.environ.get("MAX_SEQ", "52000"))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "10"))  # eval every N steps (same as sync)
SAVE_EVERY = int(os.environ.get("SAVE_EVERY", "10"))
SYNC_EVERY = int(os.environ.get("SYNC_EVERY", "10"))
KL_BETA = float(os.environ.get("KL_BETA", "0.0"))  # KL penalty vs base model (0=off)
SKIP_SHORT = int(os.environ.get("SKIP_SHORT", "1"))  # skip short tier (<4K)
MIN_CORRECT = int(os.environ.get("MIN_CORRECT", "1"))  # skip if < this correct
MAX_CORRECT = int(os.environ.get("MAX_CORRECT", "7"))  # skip if > this correct
NUM_VLLM_GPUS = int(os.environ.get("NUM_VLLM_GPUS", "1"))  # GPUs 1..N for vLLM rollouts
VLLM_BASE_PORT = 8001  # ports 8001, 8002, ...
GPU0_ROLLOUTS = int(os.environ.get("GPU0_ROLLOUTS", "1"))  # Also run vLLM on GPU 0 during rollout phase
GPU0_PORT = 8000  # port for GPU 0 vLLM (killed before training forward pass)

# Length buckets for padding — limits Triton autotune to 4 shapes
BUCKETS = [4096, 8192, 16384, 32768, 49152, 52000]

def bucket_len(seq_len):
    """Round up to nearest bucket boundary."""
    for b in BUCKETS:
        if seq_len <= b:
            return b
    return BUCKETS[-1]

# vLLM launch args matching harness
VLLM_ARGS = (
    "--tensor-parallel-size 1 "
    "--gpu-memory-utilization 0.96 "
    "--max-model-len 52000 "
    "--max-num-seqs 256 "
    "--dtype auto "
    "--kv-cache-dtype fp8 "
    "--stream-interval 200 "
    "--async-scheduling "
    "--no-enable-prefix-caching --max-num-batched-tokens 8192 --max-cudagraph-capture-size 2048 --disable-log-stats "
    "--host 0.0.0.0 --port 8000 "
    "--disable-log-stats"
)


# ═══════════════════════════════════════════════════════════════════════════════
# GRPOSolver — harness subclass, vLLM already running
# ═══════════════════════════════════════════════════════════════════════════════

class GRPOSolver(AIMO3Solver):
    def __init__(self, cfg, port=8000):
        from openai import OpenAI
        from openai_harmony import HarmonyEncodingName, load_harmony_encoding
        import harness

        self.cfg = cfg
        self.port = port
        self.base_url = f'http://0.0.0.0:{port}/v1'
        self.api_key = 'sk-local'
        self.template = harness.AIMO3Template()
        self.encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
        self.stop_token_ids = self.encoding.stop_tokens_for_assistant_actions()
        self.server_process = None
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key,
                             timeout=self.cfg.session_timeout)
        self.client_gpu0 = None

        # Wait for vLLM
        for i in range(60):
            try:
                self.client.models.list()
                print(f"  vLLM ready"); break
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError("vLLM not reachable")

        self.sandbox_pool = queue.Queue()  # unused
        self._solve_lock = threading.Lock()
        self.notebook_start_time = time.time()
        self.problems_remaining = 999
        self.problem_results = []
        self.results_log = []
        self.solve_history = []
        self.total_count = 0
        self.traces_dir = os.path.join(OUTPUT_DIR, 'traces')
        os.makedirs(self.traces_dir, exist_ok=True)

    def setup_multi_gpu_clients(self):
        """Create OpenAI clients for GPUs 1..N."""
        from openai import OpenAI
        self.gpu_clients = []
        for i in range(NUM_VLLM_GPUS):
            port = VLLM_BASE_PORT + i
            c = OpenAI(base_url=f'http://0.0.0.0:{port}/v1',
                       api_key='sk-local', timeout=self.cfg.session_timeout)
            self.gpu_clients.append(c)
        print(f"[MULTI] {len(self.gpu_clients)} GPU clients created (ports {VLLM_BASE_PORT}-{VLLM_BASE_PORT+NUM_VLLM_GPUS-1})")

    def _scan_for_answer(self, text: str):
        """Override: try strict boxed regex first, then fallback to last integer in boxed."""
        import re
        # Strict: \boxed{digits}
        matches = re.findall(r'\\boxed\s*\{\s*([0-9,]+)\s*\}', text)
        if matches:
            try:
                v = int(matches[-1].replace(',', ''))
                if 0 <= v <= 99999:
                    return v
            except ValueError:
                pass
        # Fallback: last integer inside \boxed{...anything...}
        matches = re.findall(r'\\boxed\s*\{[^}]*?(\d+)\s*\}', text)
        if matches:
            try:
                v = int(matches[-1])
                if 0 <= v <= 99999:
                    return v
            except ValueError:
                pass
        # Last resort: "final answer is N"
        matches = re.findall(r'final\s+answer\s+is\s*([0-9,]+)', text, re.IGNORECASE)
        if matches:
            try:
                v = int(matches[-1].replace(',', ''))
                if 0 <= v <= 99999:
                    return v
            except ValueError:
                pass
        return None

    def _initialize_kernels(self):
        """No-op: sandboxes are created per-attempt, not pooled."""
        pass

    def _process_attempt(self, problem, system_prompt, attempt_index, stop_event, deadline, label='', client=None):
        """Override: spawn a fresh sandbox, use it, kill it when done."""
        from harness import AIMO3Sandbox, AIMO3Tool, Conversation, Message, Role, Author
        import math, re

        sandbox = None
        local_tool = None
        python_calls = 0
        python_errors = 0
        total_tokens = 0
        final_answer = None
        end_reason = 'max_turns'
        tool_time_total = 0.0
        attempt_start = time.time()
        trace_turns = []
        logprobs_buffer = []
        attempt_seed = int(math.pow(self.cfg.seed + attempt_index, 2))

        try:
            # Spawn fresh sandbox for this attempt
            sandbox = AIMO3Sandbox(timeout=self.cfg.jupyter_timeout)
            local_tool = AIMO3Tool(
                local_jupyter_timeout=self.cfg.jupyter_timeout,
                tool_prompt=self.cfg.tool_prompt,
                sandbox=sandbox
            )

            encoding = self.encoding
            tool_config = local_tool.tool_config
            messages = self.template.apply_chat_template(
                system_prompt, problem, tool_config
            )
            conversation = Conversation.from_messages(messages)

            for _ in range(self.cfg.turns):
                if stop_event.is_set() or time.time() > deadline:
                    break

                prompt_ids = encoding.render_conversation_for_completion(conversation, Role.ASSISTANT)
                max_tokens = self.cfg.context_tokens - len(prompt_ids)

                if max_tokens < self.cfg.buffer_tokens:
                    end_reason = 'context_exhausted'
                    break

                _client = client or self.client
                stream = _client.completions.create(
                    model=self.cfg.served_model_name,
                    temperature=self.cfg.temperature,
                    logprobs=self.cfg.top_logprobs,
                    max_tokens=max_tokens,
                    prompt=prompt_ids,
                    seed=attempt_seed,
                    stream=True,
                    extra_body={
                        'min_p': self.cfg.min_p,
                        'stop_token_ids': self.stop_token_ids,
                        'return_token_ids': True,
                        'min_tokens': 50,
                    }
                )

                try:
                    token_buffer = []
                    text_chunks = []

                    for chunk in stream:
                        if stop_event.is_set() or time.time() > deadline:
                            break

                        new_tokens = chunk.choices[0].token_ids
                        new_text = chunk.choices[0].text

                        if new_tokens:
                            token_buffer.extend(new_tokens)
                            total_tokens += len(new_tokens)
                            text_chunks.append(new_text)

                            chunk_logprobs = chunk.choices[0].logprobs
                            if chunk_logprobs is not None and chunk_logprobs.top_logprobs:
                                logprobs_buffer.extend(chunk_logprobs.top_logprobs)

                        if '}' in new_text:
                            search_text = ''.join(text_chunks[-self.cfg.search_tokens:])
                            answer = self._scan_for_answer(search_text)
                            if answer is not None:
                                final_answer = answer
                                break

                finally:
                    stream.close()

                assistant_text = ''.join(text_chunks)
                trace_turns.append({
                    'role': 'assistant', 'text': assistant_text,
                    'tokens': len(token_buffer),
                    'time_s': round(time.time() - attempt_start, 3),
                })

                if final_answer is not None:
                    end_reason = 'answer_found'
                    break

                if not token_buffer:
                    end_reason = 'empty_response'
                    break

                new_messages = encoding.parse_messages_from_completion_tokens(token_buffer, Role.ASSISTANT)
                conversation.messages.extend(new_messages)
                last_message = new_messages[-1]

                if last_message.channel == 'final':
                    answer_text = last_message.content[0].text
                    final_answer = self._scan_for_answer(answer_text)
                    end_reason = 'answer_found' if final_answer is not None else 'final_channel'
                    break

                if last_message.recipient == 'python' and local_tool is not None:
                    python_calls += 1
                    t0_tool = time.time()
                    tool_responses = local_tool.process_sync_plus(last_message)
                    tool_elapsed = time.time() - t0_tool
                    tool_time_total += tool_elapsed
                    response_text = tool_responses[0].content[0].text
                    trace_turns.append({
                        'role': 'tool', 'text': response_text,
                        'time_s': round(tool_elapsed, 3),
                    })
                    if response_text.startswith('[ERROR]') or 'Traceback' in response_text or 'Error:' in response_text:
                        python_errors += 1
                    conversation.messages.extend(tool_responses)

        except Exception as exc:
            python_errors += 1
            end_reason = 'exception'
            print(f'[{label}] EXCEPTION: {type(exc).__name__}: {exc}')

        finally:
            # Kill sandbox immediately — no pool return
            if sandbox is not None:
                try:
                    sandbox.close()
                except Exception:
                    pass

        mean_entropy = self._compute_mean_entropy(logprobs_buffer)
        elapsed = time.time() - attempt_start

        conv_ids = None
        try:
            conv_ids = self.encoding.render_conversation_for_completion(conversation, Role.ASSISTANT)
        except Exception:
            pass

        result = {
            'Attempt': attempt_index + 1,
            'Answer': final_answer,
            'Response Length': total_tokens,
            'Python Calls': python_calls,
            'Python Errors': python_errors,
            'Tool Time': round(tool_time_total, 1),
            'End': end_reason,
            'Entropy': round(mean_entropy, 3),
            'Time': round(elapsed, 1),
            'conv_ids': conv_ids,
        }

        # Save trace
        if hasattr(self, 'traces_dir'):
            trace_path = os.path.join(self.traces_dir,
                f"p{self.total_count}_{label.replace('=','').replace(' ','')}_a{attempt_index}.json")
            try:
                with open(trace_path, 'w') as f:
                    json.dump({'result': {k: v for k, v in result.items() if k != 'conv_ids'},
                               'turns': trace_turns}, f)
            except Exception:
                pass

        return result

    def rollout_problem_streaming(self, problem, answer, k, result_queue, label=""):
        """Generate k rollouts, pushing each to result_queue as it finishes."""
        t0 = time.time()
        pid = hashlib.md5(problem.encode()).hexdigest()[:6]
        print(f"  [ROLLOUT] {label}p={pid} starting {k} rollouts...")
        deadline = time.time() + 86400  # no timeout — problems complete naturally
        stop_event = threading.Event()
        user_input = f'{problem} {self.cfg.preference_prompt}'

        n_done = 0
        n_correct = 0
        n_wrong = 0
        n_answered = 0
        total_tok = 0
        EARLY_STOP_THRESHOLD = 6  # if 6 same outcome, kill remaining 2
        with ThreadPoolExecutor(max_workers=k) as ex:
            futs = {ex.submit(self._process_attempt, user_input,
                              self.cfg.system_prompt, i, stop_event, deadline): i
                    for i in range(k)}
            for f in as_completed(futs):
                n_done += 1
                try:
                    r = f.result()
                    r['correct'] = (r['Answer'] is not None and
                                    int(r['Answer']) == int(answer))
                    r['has_answer'] = r['Answer'] is not None
                    r['tokens'] = r['Response Length']
                    r['_problem'] = problem
                    r['_answer'] = answer
                    r['_pid'] = pid

                    status = "OK" if r['correct'] else ("WRONG" if r['has_answer'] else "NONE")
                    if r['correct']: n_correct += 1
                    if r['has_answer'] and not r['correct']: n_wrong += 1
                    if r['has_answer']: n_answered += 1
                    total_tok += r['tokens']
                    print(f"  [{label}a{r['Attempt']-1}] {n_done}/{k} ans={r['Answer']} "
                          f"{status} tok={r['tokens']} end={r['End']}")

                    # Push to training queue immediately
                    result_queue.put(r)

                    # Early stop: 2 correct + 1 wrong = enough for diverse selection
                    # No early stop — let all 8 rollouts finish naturally.
                    # Early-stopped rollouts would get unfair "unfinished" penalties.
                except Exception as e:
                    print(f"  [{label}a?] {n_done}/{k} err: {e}")

        elapsed = time.time() - t0
        avg_tok = total_tok / max(n_done, 1)
        print(f"  [ROLLOUT] {label}p={pid} done: {n_correct}/{n_answered} correct, "
              f"{n_done - n_answered} none, {avg_tok:.0f} avg_tok, {elapsed:.0f}s")
        self.total_count += 1

    def rollout_batch_streaming(self, problems_batch, result_queue):
        """Rollout N problems concurrently, streaming results to queue."""
        t0 = time.time()
        total = len(problems_batch) * K
        print(f"[ROLLOUT BATCH] {len(problems_batch)} problems × {K} samples = {total} total rollouts")
        threads = []
        for i, p in enumerate(problems_batch):
            t = threading.Thread(
                target=self.rollout_problem_streaming,
                args=(p['problem'], p['answer'], K, result_queue, f"batch[{i}] "))
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        print(f"[ROLLOUT BATCH] done in {time.time()-t0:.0f}s")
        # Signal batch complete
        result_queue.put(None)


# ═══════════════════════════════════════════════════════════════════════════════
# Correctness-first advantages — length is a tiebreaker within each category
# ═══════════════════════════════════════════════════════════════════════════════

LENGTH_TARGET_RATIO = float(os.environ.get("LENGTH_TARGET_RATIO", "0.80"))

def compute_length_advantages(rewards, lengths, has_answers, baseline_len=None, n_correct=None, n_total=None):
    """v5 length-shaped: accuracy + proximity to LENGTH_TARGET_RATIO × mean correct length.

    Target = 0.80 × mean correct length (compresses token usage by 20%).
    Correct + at target length  → +1.3 * diff_weight  (bonus +0.3)
    Correct + far from target   → +1.0 * diff_weight  (no bonus, still positive)
    Wrong + at target length    → -1.0 * diff_weight  (baseline penalty)
    Wrong + far from target     → -1.3 * diff_weight  (extra -0.3)
    Unfinished                  → -0.5                (fixed)
    """
    adv = torch.zeros_like(rewards)
    correct = rewards > 0.5
    wrong = (~correct) & has_answers
    unfinished = (~correct) & (~has_answers)

    if n_correct is None:
        n_correct = int(correct.sum().item())
    if n_total is None:
        n_total = len(rewards)

    # Smooth difficulty weight: 1/8→1.875, 4/8→1.5, 7/8→1.125
    difficulty = n_correct / max(n_total, 1)
    diff_weight = 2.0 - difficulty

    # Target = LENGTH_TARGET_RATIO × mean correct length (encourages compression)
    if correct.sum() > 0:
        mean_len = lengths[correct].mean().item()
    elif has_answers.sum() > 0:
        mean_len = lengths[has_answers].mean().item()
    else:
        mean_len = lengths.mean().item()
    # Length compression: 0.60× for traces >= 12K, no compression below
    if mean_len >= 12000:
        target_len = mean_len * 0.60
    else:
        target_len = mean_len

    # Proximity ∈ [0, 1]: 1 at target, 0 at ≤0 or ≥2×target. Triangular kernel.
    if target_len > 0:
        rel_dist = (lengths - target_len).abs() / target_len
        proximity = (1.0 - rel_dist).clamp(min=0.0, max=1.0)
    else:
        proximity = torch.ones_like(lengths)

    correct_mag = 1.0 + 0.3 * proximity             # [1.0, 1.3]
    wrong_mag = -(1.0 + 0.3 * (1.0 - proximity))    # [-1.3, -1.0]

    if correct.sum() > 0:
        adv[correct] = correct_mag[correct] * diff_weight
    if wrong.sum() > 0:
        adv[wrong] = wrong_mag[wrong] * diff_weight
    if unfinished.sum() > 0:
        adv[unfinished] = -0.5  # fixed, no length modulation, no difficulty weighting

    return adv


def select_diverse(rollouts, max_n=4):
    """Select most informative subset from K rollouts for maximum gradient contrast.

    Picks: shortest correct, longest correct, shortest wrong, longest unfinished.
    Cuts forward pass cost while maximizing information per gradient.
    """
    correct = sorted([r for r in rollouts if r.get('correct')], key=lambda r: r['tokens'])
    wrong = sorted([r for r in rollouts if r.get('has_answer') and not r.get('correct')],
                   key=lambda r: r['tokens'])
    unfinished = sorted([r for r in rollouts if not r.get('has_answer')],
                        key=lambda r: r['tokens'], reverse=True)

    selected = []
    if correct:
        selected.append(correct[0])        # shortest correct
    if len(correct) > 1:
        selected.append(correct[-1])       # longest correct
    if wrong:
        selected.append(wrong[0])          # shortest wrong
    if unfinished:
        selected.append(unfinished[0])     # longest unfinished

    # Pad from remaining correct if needed
    remaining = [r for r in correct if r not in selected]
    while len(selected) < min(max_n, len(rollouts)) and remaining:
        selected.append(remaining.pop(0))

    return selected


def forward_pass_loss(model, conv_ids_list, advantages, max_seq=MAX_SEQ):
    """Compute Dr.GRPO loss with bucketed padding.

    Sequences are padded to bucket boundaries (4K/8K/16K/32K) so Triton
    only needs to autotune ~4 kernel shapes total. Each sequence processed
    individually (batch=1) to fit in 80GB A100 memory, but padded to bucket
    length for consistent kernel shapes.
    """
    # Filter valid rollouts and assign buckets
    MAX_FWD = int(os.environ.get("MAX_FWD", "8"))  # max rollouts per forward pass
    GPU_BUF_BUCKET = int(os.environ.get("GPU_BUF_BUCKET", "16384"))  # max bucket for GPU-buffered pass
    valid = []
    for i, conv_ids in enumerate(conv_ids_list):
        if advantages[i].abs() < 1e-8:
            continue
        if not conv_ids or len(conv_ids) < 10:
            continue
        ids = conv_ids[:max_seq]
        bkt = bucket_len(len(ids))
        valid.append((ids, advantages[i], bkt))

    if not valid:
        return 0.0, 0

    # Keep top MAX_FWD by absolute advantage (most informative for DRPO)
    if len(valid) > MAX_FWD:
        valid.sort(key=lambda x: abs(x[1].item()), reverse=True)
        valid = valid[:MAX_FWD]

    # Split into short (GPU buffers) and long (CPU offload) passes
    short_valid = [v for v in valid if v[2] <= GPU_BUF_BUCKET]
    long_valid = [v for v in valid if v[2] > GPU_BUF_BUCKET]

    # Sort each by bucket for cache-friendly processing
    short_valid.sort(key=lambda x: x[2])
    long_valid.sort(key=lambda x: x[2])

    total_loss = 0.0
    n_valid = len(valid)

    from itertools import groupby
    MAX_BATCH = int(os.environ.get("MAX_BATCH_FWD", "2"))

    def _run_batch(batch_valid, pass_label=""):
        """Process a list of (ids, adv, bucket) through forward pass."""
        nonlocal total_loss, n_valid
        for bkt, group in groupby(batch_valid, key=lambda x: x[2]):
            batch_items = list(group)
            for bi in range(0, len(batch_items), MAX_BATCH):
                chunk = batch_items[bi:bi + MAX_BATCH]
                bs = len(chunk)
                all_padded, all_attn, all_mask, all_adv = [], [], [], []
                for ids, adv, _ in chunk:
                    seq_len = len(ids)
                    pad_len = bkt - seq_len
                    all_padded.append(ids + [0] * pad_len)
                    all_attn.append([1] * seq_len + [0] * pad_len)
                    m = [0.0] * bkt
                    prompt_end = min(seq_len // 5, 2000)
                    for j in range(prompt_end, seq_len):
                        m[j] = 1.0
                    all_mask.append(m)
                    all_adv.append(adv)
                try:
                    input_ids = torch.tensor(all_padded, device="cuda")
                    attn_mask = torch.tensor(all_attn, device="cuda")
                    loss_mask = torch.tensor(all_mask, device="cuda")
                    ref_nll_sums = None
                    if KL_BETA > 0:
                        with torch.no_grad():
                            with model.disable_adapter():
                                ref_hidden = _decoder(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
                            ref_nll_sums = []
                            for si in range(bs):
                                h_ref = ref_hidden[si, :-1].contiguous()
                                labels_ref = input_ids[si, 1:].clone()
                                m_ref = loss_mask[si, 1:]
                                labels_ref[m_ref < 0.5] = -100
                                ref_nll_sums.append(_liger_ce(_lm_head_w, h_ref, labels_ref).detach())
                            del ref_hidden
                    hidden = _decoder(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
                    batch_loss = torch.tensor(0.0, device="cuda")
                    kl_sum_debug = 0.0
                    for si in range(bs):
                        h = hidden[si, :-1].contiguous()
                        labels = input_ids[si, 1:].clone()
                        shift_mask_s = loss_mask[si, 1:]
                        labels[shift_mask_s < 0.5] = -100
                        nll_sum = _liger_ce(_lm_head_w, h, labels)
                        adv_t = all_adv[si].to("cuda")
                        rollout_loss = adv_t * nll_sum / MAX_TOKENS
                        rollout_loss = torch.clamp(rollout_loss, -5.0, 5.0)
                        if KL_BETA > 0 and ref_nll_sums is not None:
                            kl_term = KL_BETA * (ref_nll_sums[si] - nll_sum) / MAX_TOKENS
                            kl_sum_debug += float((ref_nll_sums[si] - nll_sum.detach()).item())
                            rollout_loss = rollout_loss + kl_term
                        batch_loss = batch_loss + rollout_loss
                    batch_loss.backward()
                    if KL_BETA > 0 and bs > 0:
                        print(f"  [KL{pass_label}] bucket={bkt} bs={bs} mean_nll_diff={kl_sum_debug/bs:.2f}")
                    total_loss += batch_loss.item()
                    del input_ids, attn_mask, loss_mask, hidden, batch_loss
                    torch.cuda.empty_cache()
                except torch.cuda.OutOfMemoryError:
                    print(f'  [OOM{pass_label}] Skipping batch (bucket={bkt}, bs={bs})')
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    n_valid -= bs
                    for p in model.parameters():
                        if p.grad is not None:
                            p.grad = None

    # Pass 1: short sequences with GPU buffers (fast)
    if short_valid:
        print(f"  [FWD] Pass 1: {len(short_valid)} short seqs (GPU buffers, ≤{GPU_BUF_BUCKET})")
        _run_batch(short_valid, pass_label="-short")

    # Pass 2: long sequences — offload expert buffers to CPU for headroom
    if long_valid:
        print(f"  [FWD] Pass 2: {len(long_valid)} long seqs (CPU offload, >{GPU_BUF_BUCKET})")
        # Move expert buffers to CPU
        for n, mod in model.named_modules():
            for attr in list(vars(mod).keys()):
                if attr.startswith('_mxfp4_') and hasattr(mod, attr):
                    buf = getattr(mod, attr)
                    if buf is not None and buf.device.type == 'cuda':
                        mod.register_buffer(attr, buf.cpu().pin_memory(), persistent=False)
        torch.cuda.empty_cache()
        _run_batch(long_valid, pass_label="-long")
        # Move expert buffers back to GPU
        for n, mod in model.named_modules():
            for attr in list(vars(mod).keys()):
                if attr.startswith('_mxfp4_') and hasattr(mod, attr):
                    buf = getattr(mod, attr)
                    if buf is not None and buf.device.type == 'cpu':
                        mod.register_buffer(attr, buf.to('cuda'), persistent=False)
        print(f"  [FWD] Expert buffers back on GPU")

    # Average across actual forwarded rollouts
    if n_valid > 0:
        total_loss /= n_valid

    return total_loss, n_valid


# ═══════════════════════════════════════════════════════════════════════════════
# LoRA sync — merge attention LoRA into model copy, restart vLLM
# ═══════════════════════════════════════════════════════════════════════════════

def launch_vllm_multi(model_dir, include_gpu0=False):
    """Launch vLLM on GPUs 1..N (and optionally GPU 0) with harness-matching args."""
    import subprocess, signal
    # Kill all existing vLLM processes
    subprocess.run(["pkill", "-9", "-f", "vllm.entrypoints"], capture_output=True)
    time.sleep(2)
    # Kill processes on target GPUs
    for gpu_id in range(0 if include_gpu0 else 1, NUM_VLLM_GPUS + 1):
        subprocess.run(["bash", "-c",
            f"nvidia-smi --query-compute-apps=pid --format=csv,noheader --id={gpu_id} "
            "| xargs -r kill -9"], capture_output=True)
    time.sleep(2)

    gpu_port_pairs = []
    # GPU 0 vLLM (optional, for rollout phase only)
    if include_gpu0:
        gpu_port_pairs.append((0, GPU0_PORT))
    # GPUs 1..N
    for i in range(NUM_VLLM_GPUS):
        gpu_port_pairs.append((i + 1, VLLM_BASE_PORT + i))

    for gpu_id, port in gpu_port_pairs:
        subprocess.run(["bash", "-c", f"fuser -k {port}/tcp 2>/dev/null || true"], capture_output=True)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id), "VLLM_MXFP4_USE_MARLIN": "1", "NCCL_P2P_DISABLE": "1"}
        vllm_args = VLLM_ARGS.replace("--port 8000", f"--port {port}")
        cmd = (
            f"python3 -m vllm.entrypoints.openai.api_server "
            f"--model {model_dir} --served-model-name gpt-oss-120b "
            f"{vllm_args} "
            f">> {OUTPUT_DIR}/vllm_gpu{gpu_id}.log 2>&1"
        )
        subprocess.Popen(["bash", "-c", cmd], env=env)
        print(f"[MULTI] Launched vLLM on GPU {gpu_id} port {port}")

    # Wait for all servers to be ready
    from openai import OpenAI
    for gpu_id, port in gpu_port_pairs:
        client = OpenAI(base_url=f'http://0.0.0.0:{port}/v1', api_key='sk-local', timeout=120)
        for attempt in range(600):
            try:
                client.models.list()
                print(f"[MULTI] GPU {gpu_id} vLLM ready on port {port} ({attempt+1}s)")
                break
            except Exception:
                time.sleep(1)
        else:
            print(f"[MULTI] WARNING: GPU {gpu_id} vLLM on port {port} failed to start in 600s")


def kill_gpu0_vllm():
    """Kill vLLM on GPU 0 to free memory for training forward pass."""
    import subprocess
    subprocess.run(["bash", "-c", f"fuser -k {GPU0_PORT}/tcp 2>/dev/null || true"], capture_output=True)
    subprocess.run(["bash", "-c",
        "nvidia-smi --query-compute-apps=pid --format=csv,noheader --id=0 "
        "| xargs -r kill -9"], capture_output=True)
    time.sleep(2)
    torch.cuda.empty_cache()
    print("[GPU0] Killed vLLM on GPU 0, freed memory for training")


def launch_gpu0_vllm(model_dir):
    """Launch vLLM on GPU 0 for rollout phase."""
    import subprocess
    subprocess.run(["bash", "-c", f"fuser -k {GPU0_PORT}/tcp 2>/dev/null || true"], capture_output=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "VLLM_MXFP4_USE_MARLIN": "1", "NCCL_P2P_DISABLE": "1"}
    vllm_args = VLLM_ARGS.replace("--port 8000", f"--port {GPU0_PORT}")
    cmd = (
        f"python3 -m vllm.entrypoints.openai.api_server "
        f"--model {model_dir} --served-model-name gpt-oss-120b "
        f"{vllm_args} "
        f">> {OUTPUT_DIR}/vllm_gpu0.log 2>&1"
    )
    subprocess.Popen(["bash", "-c", cmd], env=env)
    from openai import OpenAI
    client = OpenAI(base_url=f'http://0.0.0.0:{GPU0_PORT}/v1', api_key='sk-local', timeout=120)
    for attempt in range(600):
        try:
            client.models.list()
            print(f"[GPU0] vLLM ready on GPU 0 port {GPU0_PORT} ({attempt+1}s)")
            return
        except Exception:
            time.sleep(1)
    print(f"[GPU0] WARNING: vLLM on GPU 0 failed to start in 600s")


def sync_lora_to_vllm(model, tokenizer, solver, step=0):
    """Merge attention LoRA into base shards → restart vLLM with merged model.

    Does NOT modify the training model — merges on CPU from saved adapter.
    """
    from safetensors.torch import load_file, save_file
    from safetensors import safe_open
    t0 = time.time()
    adapter_dir = os.path.join(OUTPUT_DIR, "sync_adapter")
    merged_dir = os.path.join(os.path.dirname(MODEL), "grpo-merged")
    src_dir = MODEL  # use the configured base model, not hardcoded pruned
    print(f"[SYNC] Saving adapter and merging...")

    # 1. Save current LoRA adapter (doesn't modify training model)
    model.save_pretrained(adapter_dir)

    # Keep versioned copy so we never lose a checkpoint
    import shutil as _shutil
    versioned_dir = os.path.join(OUTPUT_DIR, f"adapter_step_{step:04d}")
    _shutil.copytree(adapter_dir, versioned_dir, dirs_exist_ok=True)
    print(f"[SYNC] Saved versioned adapter to {versioned_dir}")

    # 2. Merge attention LoRA into base model shards on CPU
    os.makedirs(merged_dir, exist_ok=True)
    import glob, shutil

    adapter_state = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))

    # Copy all base model files
    for f in glob.glob(f"{src_dir}/*"):
        dst = os.path.join(merged_dir, os.path.basename(f))
        if not os.path.exists(dst):
            shutil.copy2(f, dst)

    # Merge LoRA deltas into attention weights in each shard
    shard_files = sorted(glob.glob(f"{src_dir}/*.safetensors"))
    scaling = ALPHA / RANK
    for shard_path in shard_files:
        tensors = {}
        patched = False
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                tensors[key] = sf.get_tensor(key)
        for key in list(tensors.keys()):
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                if proj in key and "weight" in key and "lora" not in key:
                    base_key = key.replace(".weight", "")
                    lora_a_key = f"base_model.model.{base_key}.lora_A.weight"
                    lora_b_key = f"base_model.model.{base_key}.lora_B.weight"
                    if lora_a_key in adapter_state and lora_b_key in adapter_state:
                        A = adapter_state[lora_a_key].float()
                        B = adapter_state[lora_b_key].float()
                        delta = (B @ A) * scaling
                        tensors[key] = (tensors[key].float() + delta).to(tensors[key].dtype)
                        patched = True
        if patched:
            save_file(tensors, os.path.join(merged_dir, os.path.basename(shard_path)))
        del tensors

    # Ensure config reflects pruned expert count
    cfg_path = os.path.join(merged_dir, "config.json")
    if os.path.exists(cfg_path):
        import json as _json
        cfg = _json.load(open(cfg_path))
        if cfg.get("num_local_experts", 128) != 100:
            cfg["num_local_experts"] = 100
            _json.dump(cfg, open(cfg_path, "w"), indent=2)
            print(f"[SYNC] Fixed config: num_local_experts=100")

    # 3. Restart all vLLM servers with merged model
    launch_vllm_multi(merged_dir)
    print(f"[SYNC] All vLLM servers restarted with merged LoRA in {time.time()-t0:.0f}s")


# ═══════════════════════════════════════════════════════════════════════════════
# Monitor
# ═══════════════════════════════════════════════════════════════════════════════

class Monitor:
    def __init__(self):
        self.baseline = None
        self.hist = []

    def update(self, avg_tokens):
        self.hist.append(avg_tokens)
        valid = [t for t in self.hist if t > 0]
        if self.baseline is None and len(valid) >= 10:
            self.baseline = sum(valid[:10]) / 10
            print(f"  [Monitor] Baseline (10-step avg): {self.baseline:.0f} tokens")

    def check_abort(self, step):
        # Disabled — token count varies by problem difficulty tier, not model quality
        return False


# ═══════════════════════════════════════════════════════════════════════════════
# Eval
# ═══════════════════════════════════════════════════════════════════════════════

# 4 canary eval problems
EVAL_PROBLEMS = [
    {"id": "dd7f5e", "answer": "160"},   # 7/5 — canary, drops first
    {"id": "424e18", "answer": "21818"},  # 7/2 — second canary
    {"id": "a295e9", "answer": "520"},    # 7/1 — sensitive
    {"id": "26de63", "answer": "32951"},  # 7/0 — sanity check
]
EVAL_K = 8  # samples per eval problem

def run_eval(solver, step):
    """Run eval on 4 canary problems, 8 samples each, 4 concurrent.
    Prints results table matching baseline format."""
    # Load problem text from eval_problems.jsonl or reference.csv
    ep_map = {}
    if os.path.exists(EVAL_FILE):
        for l in open(EVAL_FILE):
            p = json.loads(l)
            ep_map[p['id']] = p['problem']
    # Fallback: load from reference.csv
    if len(ep_map) < 4:
        import csv
        ref = os.environ.get("REFERENCE_CSV", os.path.join(PROJECT_ROOT, "data/reference.csv"))
        if os.path.exists(ref):
            for row in csv.DictReader(open(ref)):
                ep_map[row['id']] = row['problem']

    eval_list = []
    for ep in EVAL_PROBLEMS:
        if ep['id'] in ep_map:
            eval_list.append({**ep, 'problem': ep_map[ep['id']]})

    if not eval_list:
        print(f"  [EVAL] No eval problems found, skipping")
        return

    print(f"\n{'='*100}")
    print(f"  EVAL at step {step} — {len(eval_list)} problems × {EVAL_K} samples")
    print(f"{'='*100}")

    log = os.path.join(OUTPUT_DIR, "eval_log.csv")
    if not os.path.exists(log):
        with open(log, "w") as f:
            f.write("step,id,correct,wrong,none,avg_correct_tok,avg_wrong_tok,elapsed\n")

    # Run all 4 problems concurrently via streaming
    results_by_id = defaultdict(list)
    dummy_q = queue.Queue()

    def run_one(ep):
        t0 = time.time()
        solver.rollout_problem_streaming(
            ep['problem'], ep['answer'], EVAL_K, dummy_q,
            label=f"eval-{ep['id']} ")
        return ep['id'], time.time() - t0

    with ThreadPoolExecutor(max_workers=len(eval_list)) as ex:
        futs = {ex.submit(run_one, ep): ep['id'] for ep in eval_list}
        timings = {}
        for f in as_completed(futs):
            eid, elapsed = f.result()
            timings[eid] = elapsed

    # Drain queue
    while not dummy_q.empty():
        r = dummy_q.get()
        # Match to eval problem by answer
        for ep in eval_list:
            if r.get('_pid') == hashlib.md5(ep['problem'].encode()).hexdigest()[:6]:
                results_by_id[ep['id']].append(r)
                break

    # Print results table with per-trace token stats
    total_correct = 0
    total_wrong = 0
    all_correct_toks = []
    all_wrong_toks = []
    total_problems = len(eval_list)

    print(f"\n  {'='*100}")
    print(f"  | {'ID':>8} | {'C/W/N':>7} | {'Avg C':>7} | {'Avg W':>7} | {'Answer':>7} | {'GT':>7} | {'Status':>6} | {'Time':>5} |")
    print(f"  |{'-'*10}|{'-'*9}|{'-'*9}|{'-'*9}|{'-'*9}|{'-'*9}|{'-'*8}|{'-'*7}|")

    for ep in eval_list:
        rs = results_by_id.get(ep['id'], [])
        correct_rs = [r for r in rs if r.get('correct')]
        wrong_rs = [r for r in rs if r.get('has_answer') and not r.get('correct')]
        nc = len(correct_rs)
        nw = len(wrong_rs)
        n_none = len(rs) - nc - nw
        elapsed = timings.get(ep['id'], 0)

        avg_c = sum(r.get('tokens', 0) for r in correct_rs) / max(nc, 1)
        avg_w = sum(r.get('tokens', 0) for r in wrong_rs) / max(nw, 1)
        all_correct_toks.extend(r.get('tokens', 0) for r in correct_rs)
        all_wrong_toks.extend(r.get('tokens', 0) for r in wrong_rs)

        from collections import Counter
        answers = [r.get('Answer') for r in rs if r.get('has_answer')]
        most_common = Counter(answers).most_common(1)
        best_ans = most_common[0][0] if most_common else "N/A"
        status = "OK" if str(best_ans) == str(ep['answer']) else "WRONG"

        total_correct += nc
        total_wrong += nw

        print(f"  | {ep['id']:>8} | {nc}/{nw}/{n_none:>1} | {avg_c:>5.0f}t | {avg_w:>5.0f}t | {best_ans:>7} | {ep['answer']:>7} | {status:>6} | {elapsed:>3.0f}s |")

        with open(log, "a") as f:
            f.write(f"{step},{ep['id']},{nc},{nw},{n_none},{avg_c:.0f},{avg_w:.0f},{elapsed:.0f}\n")

    print(f"  {'='*100}")
    agg_c = sum(all_correct_toks) / max(len(all_correct_toks), 1)
    agg_w = sum(all_wrong_toks) / max(len(all_wrong_toks), 1)
    n_ok = sum(1 for ep in eval_list
               if sum(1 for r in results_by_id.get(ep['id'], []) if r.get('correct'))
               >= sum(1 for r in results_by_id.get(ep['id'], []) if r.get('has_answer')) / 2)
    print(f"  EVAL: {n_ok}/{total_problems} problems | {total_correct}C/{total_wrong}W across {EVAL_K*total_problems} samples | avg_correct={agg_c:.0f}t avg_wrong={agg_w:.0f}t")
    print(f"  {'='*100}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# Main — streaming pipelined training
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print(f"Dr.GRPO v5 | pure accuracy, difficulty-weighted, no length signal")
    print(f"  model={MODEL} rank={RANK} lr={LR} k={K} steps={MAX_STEPS}")
    print(f"  skip_short={SKIP_SHORT} min_correct={MIN_CORRECT} max_correct={MAX_CORRECT}")
    print("=" * 60)

    # --- Training model on GPU 0 ---
    from kernels.qat_all import load_mxfp4_model, patch_mxfp4_model_for_qat
    from peft import LoraConfig, get_peft_model
    from kernels.flex_attention_gptoss import patch_attention_for_training

    os.environ.setdefault("GPU_BUFFERS", "1")  # Expert buffers on GPU — short seqs fast, long seqs offload
    model, tokenizer = load_mxfp4_model(MODEL, device="cuda")
    RESUME_ADAPTER = os.environ.get("RESUME_ADAPTER", "")
    if RESUME_ADAPTER and os.path.exists(RESUME_ADAPTER):
        from peft import PeftModel
        print(f"Resuming from adapter: {RESUME_ADAPTER}")
        model = PeftModel.from_pretrained(model, RESUME_ADAPTER, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=RANK, lora_alpha=ALPHA, lora_dropout=0, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    patch_attention_for_training(model)
    patch_mxfp4_model_for_qat(model, rank=RANK, alpha=ALPHA, model_path=MODEL, skip_fake_quant=True)
    for n, p in model.named_parameters():
        if 'qat_' in n: p.requires_grad_(False)
    torch.cuda.empty_cache()

    # Liger fused linear cross-entropy: skip lm_head logits materialization (~30 GB savings at 40K)
    from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
    global _decoder, _lm_head_w, _liger_ce
    _decoder = model.base_model.model.model    # GptOssModel (no lm_head)
    _lm_head_w = model.base_model.model.lm_head.weight  # [vocab, hidden]
    _liger_ce = LigerFusedLinearCrossEntropyLoss(reduction='sum', ignore_index=-100)
    print(f"[LIGER] Fused CE wired: lm_head shape={tuple(_lm_head_w.shape)}")

    tp = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable: {tp:,} ({tp/1e6:.1f}M)")

    START_STEP = int(os.environ.get("START_STEP", "0"))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: min(1.0, (s + START_STEP + 1) / WARMUP))

    # --- Launch vLLM on all GPUs (GPU 0 included for rollouts) ---
    launch_vllm_multi(MODEL, include_gpu0=GPU0_ROLLOUTS)

    # --- Solver ---
    cfg = CFG()
    cfg.served_model_name = 'gpt-oss-120b'
    cfg.context_tokens = 52000
    cfg.turns = 512  # default 128 caps at ~16K tokens — need more for 32K context
    cfg.attempts = K
    cfg.workers = K * N_PROBLEMS
    cfg.early_stop = K + 1  # disable early stop
    solver = GRPOSolver(cfg, port=VLLM_BASE_PORT)
    solver.setup_multi_gpu_clients()

    # --- Data: medium + long only (skip short tier if SKIP_SHORT) ---
    all_problems = [json.loads(l) for l in open(DATA_FILE)]
    n_short = sum(1 for p in all_problems if p.get('trace_tokens', 0) < 4000)
    n_med = sum(1 for p in all_problems if 4000 <= p.get('trace_tokens', 0) < 12000)
    n_long = sum(1 for p in all_problems if p.get('trace_tokens', 0) >= 12000)
    if SKIP_SHORT:
        problems_flat = [p for p in all_problems if p.get('trace_tokens', 0) >= 4000]
        print(f"Loaded {len(all_problems)} problems (short={n_short}, med={n_med}, long={n_long})")
        print(f"  Skipping short tier → {len(problems_flat)} problems (med+long)")
    else:
        problems_flat = all_problems
        print(f"Loaded {len(problems_flat)} problems (short={n_short}, med={n_med}, long={n_long})")
    # v5: Sort by difficulty (signal field, hardest first).
    # signal = "C/N" where C correct out of N rollouts. Lower fraction = harder.
    def _parse_signal(p):
        s = p.get('signal', '5/8')
        try:
            c, n = s.split('/')
            return int(c) / int(n)
        except: return 0.5
    random.shuffle(problems_flat)  # random mix of difficulties
    n_hard = sum(1 for p in problems_flat if _parse_signal(p) < 0.5)
    n_easy = len(problems_flat) - n_hard
    print(f"  Sorted by signal (hardest first): {n_hard} hard (<0.5), {n_easy} easy (>=0.5)")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUTPUT_DIR, "loss_curve.csv")
    if START_STEP == 0 or not os.path.exists(csv_path):
        with open(csv_path, "w") as f: f.write("step,loss,reward,tokens,n_valid,elapsed\n")
    # else: append to existing CSV on resume

    monitor = Monitor()
    pidx = START_STEP * N_PROBLEMS  # skip problems already trained on
    MIN_ROLLOUTS_PER_STEP = int(os.environ.get("MIN_ROLLOUTS", "16"))
    MIN_PROBLEMS_PER_STEP = int(os.environ.get("MIN_PROBLEMS", "2"))
    QUEUE_BEFORE_TRAIN = int(os.environ.get("QUEUE_BEFORE_TRAIN", "2"))

    # --- Continuous rollout + training ---
    print("\n" + "=" * 60 + "\nTRAINING (continuous batch)\n" + "=" * 60)

    # Shared queue: rollout threads push results, training loop consumes
    result_queue = queue.Queue()

    # Accumulator: collect rollouts grouped by problem
    pending = defaultdict(list)  # pid → [rollouts]
    completed_problems = []  # list of (pid, [rollouts]) ready for training

    # Rollout cache — save completed problems to disk for restart resilience
    rollout_cache_path = os.path.join(OUTPUT_DIR, "rollout_cache.jsonl")

    def save_rollout(pid, rollouts):
        """Append a completed problem's rollouts to the cache file."""
        # Only save the fields needed for training
        entry = {'pid': pid, 'rollouts': [
            {k: v for k, v in r.items() if k in (
                'Answer', 'correct', 'has_answer', 'tokens', 'Response Length',
                '_problem', '_answer', '_pid', '_advantage', 'conv_ids', 'End',
                'Attempt', 'Python Calls', 'Python Errors', '_skip'
            )} for r in rollouts
        ]}
        # Convert tensor values to float
        for r in entry['rollouts']:
            for k, v in r.items():
                if hasattr(v, 'item'):
                    r[k] = v.item()
        with open(rollout_cache_path, 'a') as f:
            f.write(json.dumps(entry) + '\n')

    def load_cached_rollouts():
        """Load completed problems from cache file."""
        if not os.path.exists(rollout_cache_path):
            return []
        loaded = []
        for line in open(rollout_cache_path):
            entry = json.loads(line)
            loaded.append((entry['pid'], entry['rollouts']))
        print(f"[CACHE] Loaded {len(loaded)} cached rollout problems")
        return loaded

    # Load any cached rollouts from previous run
    completed_problems.extend(load_cached_rollouts())

    # === WORKER POOL MODEL ===
    # Sample queue: (problem_text, answer, attempt_index, pid, label)
    sample_queue = queue.Queue()
    all_workers_stop = threading.Event()

    WORKERS_PER_GPU = int(os.environ.get("WORKERS_PER_GPU", "32"))

    def gpu_worker(gpu_id, client):
        """Pull samples from queue, create sandbox, infer, push result."""
        while not all_workers_stop.is_set():
            try:
                item = sample_queue.get(timeout=1)
            except queue.Empty:
                continue
            problem, answer, attempt_idx, pid, label = item
            try:
                r = solver._process_attempt(
                    f'{problem} {solver.cfg.preference_prompt}',
                    solver.cfg.system_prompt, attempt_idx,
                    all_workers_stop, time.time() + 86400,
                    label=f"p={pid} ", client=client)
                r['correct'] = (r['Answer'] is not None and
                                int(r['Answer']) == int(answer))
                r['has_answer'] = r['Answer'] is not None
                r['tokens'] = r['Response Length']
                r['_problem'] = problem
                r['_answer'] = answer
                r['_pid'] = pid
                status = "OK" if r['correct'] else ("WRONG" if r['has_answer'] else "NONE")
                print(f"  [p={pid} a{attempt_idx}] ans={r['Answer']} "
                      f"{status} tok={r['tokens']} end={r['End']} G{gpu_id}")
                result_queue.put(r)
            except Exception as e:
                print(f"  [p={pid} a{attempt_idx}] G{gpu_id} err: {e}")
                result_queue.put({
                    'Answer': None, 'Response Length': 0, 'Attempt': attempt_idx + 1,
                    'Python Calls': 0, 'Python Errors': 0, 'End': 'exception',
                    'correct': False, 'has_answer': False, 'tokens': 0,
                    '_problem': problem, '_answer': answer, '_pid': pid, '_skip': True,
                })
            sample_queue.task_done()

    def fill_sample_queue(n_problems):
        """Add n_problems × K samples to the queue."""
        nonlocal pidx
        added = 0
        for _ in range(n_problems):
            p = problems_flat[pidx % len(problems_flat)]
            pidx += 1
            pid = hashlib.md5(p['problem'].encode()).hexdigest()[:6]
            tt = p.get('trace_tokens', 0)
            tier = 'hard' if tt >= 12000 else ('med' if tt >= 4000 else 'short')
            print(f"  [PICK] pidx={pidx-1} p={pid} tier={tier} trace_tokens={tt}")
            for i in range(K):
                sample_queue.put((p['problem'], p['answer'], i, pid, f"p={pid}"))
            added += 1
        return added

    def collect_results():
        """Drain result_queue into pending/completed_problems."""
        while not result_queue.empty():
            try:
                r = result_queue.get_nowait()
                pid = r['_pid']
                pending[pid].append(r)
                if len(pending[pid]) == K:
                    rollouts = pending.pop(pid)
                    n_correct = sum(1 for x in rollouts if x.get('correct'))
                    if n_correct == 0:
                        # 0/8 correct — skip, add replacement problem
                        print(f"  [SKIP] p={pid} 0/{len(rollouts)} correct, adding replacement")
                        fill_sample_queue(1)
                    else:
                        completed_problems.append((pid, rollouts))
                        save_rollout(pid, rollouts)
            except queue.Empty:
                break

    def wait_for_problems(target):
        """Block until target problems are complete."""
        while len(completed_problems) < target:
            try:
                r = result_queue.get(timeout=2)
                pid = r['_pid']
                pending[pid].append(r)
                if len(pending[pid]) == K:
                    rollouts = pending.pop(pid)
                    n_correct = sum(1 for x in rollouts if x.get('correct'))
                    if n_correct == 0:
                        print(f"  [SKIP] p={pid} 0/{len(rollouts)} correct, adding replacement")
                        fill_sample_queue(1)
                    elif n_correct > MAX_CORRECT:
                        print(f"  [SKIP] p={pid} {n_correct}/{len(rollouts)} correct > max={MAX_CORRECT}, too easy")
                        fill_sample_queue(1)
                    elif n_correct < MIN_CORRECT:
                        print(f"  [SKIP] p={pid} {n_correct}/{len(rollouts)} correct < min={MIN_CORRECT}")
                        fill_sample_queue(1)
                    else:
                        completed_problems.append((pid, rollouts))
                        save_rollout(pid, rollouts)
                        if len(completed_problems) % 4 == 0:
                            print(f"[QUEUE] {len(completed_problems)}/{target} problems ready")
            except queue.Empty:
                continue

    # Start worker pools — GPUs 1..N always, GPU 0 if GPU0_ROLLOUTS
    all_gpu_workers = []
    gpu0_workers = []  # tracked separately so we can pause them during training
    gpu0_stop = threading.Event()  # signal GPU 0 workers to pause

    def gpu0_worker(client):
        """GPU 0 worker — pauses when gpu0_stop is set."""
        while not all_workers_stop.is_set():
            if gpu0_stop.is_set():
                time.sleep(0.5)
                continue
            try:
                item = sample_queue.get(timeout=1)
            except queue.Empty:
                continue
            problem, answer, attempt_idx, pid, label = item
            # Check again after getting item — if stopped, put it back
            if gpu0_stop.is_set():
                sample_queue.put(item)
                continue
            try:
                r = solver._process_attempt(
                    f'{problem} {solver.cfg.preference_prompt}',
                    solver.cfg.system_prompt, attempt_idx,
                    all_workers_stop, time.time() + 86400,
                    label=f"p={pid} ", client=client)
                r['correct'] = (r['Answer'] is not None and
                                int(r['Answer']) == int(answer))
                r['has_answer'] = r['Answer'] is not None
                r['tokens'] = r['Response Length']
                r['_problem'] = problem
                r['_answer'] = answer
                r['_pid'] = pid
                status = "OK" if r['correct'] else ("WRONG" if r['has_answer'] else "NONE")
                print(f"  [p={pid} a{attempt_idx}] ans={r['Answer']} "
                      f"{status} tok={r['tokens']} end={r['End']} G0")
                result_queue.put(r)
            except Exception as e:
                print(f"  [p={pid} a{attempt_idx}] G0 err: {e}")
                result_queue.put({
                    'Answer': None, 'Response Length': 0, 'Attempt': attempt_idx + 1,
                    'Python Calls': 0, 'Python Errors': 0, 'End': 'exception',
                    'correct': False, 'has_answer': False, 'tokens': 0,
                    '_problem': problem, '_answer': answer, '_pid': pid, '_skip': True,
                })
            sample_queue.task_done()

    # GPU 0 workers (pausable)
    if GPU0_ROLLOUTS:
        from openai import OpenAI as _OAI
        gpu0_client = _OAI(base_url=f'http://0.0.0.0:{GPU0_PORT}/v1', api_key='sk-local', timeout=600)
        for _ in range(WORKERS_PER_GPU):
            t = threading.Thread(target=gpu0_worker, args=(gpu0_client,), daemon=True)
            t.start()
            gpu0_workers.append(t)
        print(f"[POOL] {len(gpu0_workers)} workers on GPU 0 (pausable)")

    # GPUs 1..N workers (always running)
    for i in range(NUM_VLLM_GPUS):
        gpu_id = i + 1
        client = solver.gpu_clients[i]
        for _ in range(WORKERS_PER_GPU):
            t = threading.Thread(target=gpu_worker, args=(gpu_id, client), daemon=True)
            t.start()
            all_gpu_workers.append(t)
    total_workers = len(all_gpu_workers) + len(gpu0_workers)
    n_gpus = NUM_VLLM_GPUS + (1 if GPU0_ROLLOUTS else 0)
    print(f"[POOL] {total_workers} workers across {n_gpus} GPUs ({WORKERS_PER_GPU}/GPU)")

    # === SIMPLE CONTINUOUS LOOP ===
    # GPUs 1-3 generate continuously, GPU 0 trains as problems complete.
    # Every SYNC_EVERY steps: save checkpoint, merge LoRA, reload vLLMs, run eval.

    # Seed the queue with initial problems
    INITIAL_DISPATCH = int(os.environ.get("INITIAL_DISPATCH", "20"))
    fill_sample_queue(INITIAL_DISPATCH)
    print(f"[DISPATCH] Initial dispatch: {INITIAL_DISPATCH} problems × {K} = {INITIAL_DISPATCH*K} samples")

    step = START_STEP
    while step < MAX_STEPS:
        # --- Wait for MIN_PROBLEMS_PER_STEP completed problems ---
        collect_results()

        # Keep GPUs fed — always have work in the queue
        if sample_queue.qsize() < K * 6:
            n_extra = 6
            fill_sample_queue(n_extra)
            print(f"[DISPATCH] +{n_extra} problems (queue had {sample_queue.qsize()-n_extra*K} samples)")

        stall_count = 0
        while len(completed_problems) < MIN_PROBLEMS_PER_STEP:
            try:
                r = result_queue.get(timeout=2)
                stall_count = 0
                pid = r['_pid']
                pending[pid].append(r)
                if len(pending[pid]) == K:
                    rollouts = pending.pop(pid)
                    n_correct = sum(1 for x in rollouts if x.get('correct'))
                    if n_correct == 0:
                        print(f"  [SKIP] p={pid} 0/{len(rollouts)} correct, replacing")
                        fill_sample_queue(1)
                    else:
                        completed_problems.append((pid, rollouts))
                        save_rollout(pid, rollouts)
            except queue.Empty:
                stall_count += 1
                # Keep queue fed while waiting
                if sample_queue.qsize() < K * 4:
                    fill_sample_queue(4)
                if stall_count > 30:  # 60s no results
                    qsz = sample_queue.qsize()
                    n_pend = sum(len(v) for v in pending.values())
                    print(f"[WATCHDOG] 60s stall. queue={qsz} pending={n_pend} completed={len(completed_problems)}")
                    stall_count = 0
                continue

        # --- Take problems for this step ---
        step_problems = []
        while completed_problems and len(step_problems) < MIN_PROBLEMS_PER_STEP:
            step_problems.append(completed_problems.pop(0))

        # --- Pause GPU 0 and free memory for training ---
        if GPU0_ROLLOUTS:
            gpu0_stop.set()  # pause GPU 0 workers
            time.sleep(1)  # let in-flight requests drain
            kill_gpu0_vllm()  # kill vLLM on GPU 0, free ~90GB

        # --- Train ---
        t0 = time.time()
        n_rollouts = sum(len(rs) for _, rs in step_problems)
        print(f"[TRAIN] Step {step}: {n_rollouts} rollouts from {len(step_problems)} problems "
              f"({len(completed_problems)} queued, queue={sample_queue.qsize()})")
        optimizer.zero_grad()
        step_loss = step_reward = step_tokens = 0.0
        step_n_valid = 0

        for pi, (pid, rollouts) in enumerate(step_problems):
            rollouts = [r for r in rollouts if not r.get('_skip')]
            if not rollouts: continue
            n_correct = sum(1 for r in rollouts if r.get('correct'))
            n_answered = sum(1 for r in rollouts if r.get('has_answer'))
            if n_correct == 0:
                print(f"  [SKIP-TRAIN] p={pid} 0 correct, skipping")
                continue
            if n_correct < MIN_CORRECT:
                print(f"  [SKIP-TRAIN] p={pid} {n_correct} correct < min={MIN_CORRECT}, skipping")
                continue
            if n_correct > MAX_CORRECT:
                print(f"  [SKIP-TRAIN] p={pid} {n_correct} correct > max={MAX_CORRECT}, skipping (too easy)")
                continue
            rewards = torch.tensor([1.0 if r["correct"] else 0.0 for r in rollouts])
            has_answers = torch.tensor([1.0 if r.get("has_answer") else 0.0 for r in rollouts]) > 0.5
            lengths = torch.tensor([float(r["tokens"]) for r in rollouts])
            pct = rewards.mean().item()

            print(f"[TRAIN] Step {step} prob {pi}: p={pid} correct={n_correct}/{len(rollouts)} "
                  f"answered={n_answered}")

            step_reward += pct
            step_tokens += lengths.mean().item()

            advantages = compute_length_advantages(
                rewards, lengths, has_answers, baseline_len=None,
                n_correct=n_correct, n_total=len(rollouts))

            for i, r in enumerate(rollouts):
                r['_advantage'] = advantages[i]

            nc = sum(1 for r in rollouts if r.get('correct'))
            nw = sum(1 for r in rollouts if r.get('has_answer') and not r.get('correct'))
            nu = sum(1 for r in rollouts if not r.get('has_answer'))
            print(f"  [ALL] p={pid}: {len(rollouts)} rollouts (correct={nc}, wrong={nw}, unfinished={nu})")

            conv_ids_list = []
            adv_list = []
            for r in rollouts:
                adv_val = r['_advantage']
                if adv_val.abs() < 1e-8:
                    continue
                cids = r.get('conv_ids', [])
                if cids and len(cids) > 10:
                    conv_ids_list.append(cids)
                    adv_list.append(adv_val)

            if conv_ids_list:
                loss, nv = forward_pass_loss(
                    model, conv_ids_list, torch.stack(adv_list))
                step_loss += loss
                step_n_valid += nv

        n_probs = max(len(step_problems), 1)

        train_elapsed = time.time() - t0
        peak_gb = torch.cuda.max_memory_allocated(0) / 1e9
        print(f"[TRAIN] Step {step}: forward pass done, {step_n_valid} valid, "
              f"loss={step_loss:.4f}, {train_elapsed:.0f}s, peak_gpu={peak_gb:.1f}GB")
        torch.cuda.reset_peak_memory_stats(0)

        if step_n_valid > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            print(f"[TRAIN] Step {step}: grad_norm={grad_norm:.4f} (clipped to 1.0)")
            optimizer.step()
            scheduler.step()

        avg_r = step_reward / n_probs
        avg_t = step_tokens / n_probs

        print(f"Step {step:3d}/{MAX_STEPS}: loss={step_loss:.4f} reward={avg_r:.2f} "
              f"tokens={avg_t:.0f} n_valid={step_n_valid} n_probs={n_probs} elapsed={train_elapsed:.0f}s")
        with open(csv_path, "a") as f:
            f.write(f"{step},{step_loss:.6f},{avg_r:.4f},{avg_t:.0f},{step_n_valid},{train_elapsed:.1f}\n")

        monitor.update(avg_t)

        # --- Restart GPU 0 vLLM for rollouts ---
        if GPU0_ROLLOUTS and not ((step + 1) % SYNC_EVERY == 0 and step > START_STEP):
            # Don't restart if we're about to sync (sync restarts all vLLMs anyway)
            launch_gpu0_vllm(os.path.join(os.path.dirname(MODEL), "grpo-merged") if os.path.exists(os.path.join(os.path.dirname(MODEL), "grpo-merged")) else MODEL)
            gpu0_stop.clear()  # resume GPU 0 workers

        # --- Save checkpoint ---
        if (step + 1) % SAVE_EVERY == 0:
            ckpt = os.path.join(OUTPUT_DIR, f"checkpoint-{step+1}")
            model.save_pretrained(ckpt); tokenizer.save_pretrained(ckpt)
            print(f"[SAVE] Checkpoint saved to {ckpt}")

        # --- SYNC: merge LoRA, reload vLLMs, eval ---
        if (step + 1) % SYNC_EVERY == 0 and step > START_STEP:
            print(f"[SYNC] Step {step+1}: merging LoRA into base...")
            import subprocess
            subprocess.run(["pkill", "-9", "-f", "xpython"], capture_output=True)
            time.sleep(2)
            # Clear rollout cache (trained data consumed)
            if os.path.exists(rollout_cache_path):
                os.remove(rollout_cache_path)
            sync_lora_to_vllm(model, tokenizer, solver, step=step+1)
            solver.setup_multi_gpu_clients()
            # Restart GPU 0 vLLM with merged model
            if GPU0_ROLLOUTS:
                launch_gpu0_vllm(os.path.join(os.path.dirname(MODEL), "grpo-merged"))
                gpu0_stop.clear()
            print(f"[SYNC] Done. Rollouts continue on GPUs 0-{NUM_VLLM_GPUS}.")
            # Eval in background
            if (step + 1) % EVAL_EVERY == 0:
                eval_thread = threading.Thread(
                    target=run_eval, args=(solver, step+1), daemon=True)
                eval_thread.start()
                print(f"[EVAL] Running eval for step {step+1} in background")

        step += 1

    # Cleanup
    all_workers_stop.set()
    model.save_pretrained(os.path.join(OUTPUT_DIR, "checkpoint-final"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "checkpoint-final"))
    print("\nDone.")


if __name__ == "__main__":
    main()
