#!/usr/bin/env python
# coding: utf-8
from __future__ import annotations

import builtins
import contextlib
import gc
import hashlib
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

_display = getattr(builtins, 'display', lambda *a, **kw: print(*a))


def _configure_runtime_env() -> None:
    """Apply standalone inference environment defaults (only when run as __main__)."""
    os.environ.setdefault('TRANSFORMERS_NO_TF', '1')
    os.environ.setdefault('TRANSFORMERS_NO_FLAX', '1')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('TRITON_PTXAS_PATH', '/usr/local/cuda/bin/ptxas')
    os.environ.setdefault('PYDEVD_DISABLE_FILE_VALIDATION', '1')
    os.environ.setdefault('TORCH_LOGS', '-all')
    os.environ.setdefault('VLLM_MXFP4_USE_MARLIN', '1')


try:
    from jupyter_client import KernelManager
except ImportError:
    KernelManager = None

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import polars as pl
except ImportError:
    pl = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from openai_harmony import (
        HarmonyEncodingName,
        load_harmony_encoding,
        SystemContent,
        ReasoningEffort,
        ToolNamespaceConfig,
        Author,
        Message,
        Role,
        TextContent,
        Conversation,
    )
except ImportError:
    HarmonyEncodingName = None
    load_harmony_encoding = None
    SystemContent = None
    ReasoningEffort = None
    ToolNamespaceConfig = None
    Author = None
    Message = None
    Role = None
    TextContent = None
    Conversation = None

try:
    from transformers import set_seed
except ImportError:
    set_seed = None
# kaggle_evaluation not available outside Kaggle — loaded only on Kaggle rerun in __main__

JUPYTER_INIT_CODE = """
import os, sys, warnings, math, itertools, collections, random, functools, fractions, decimal
warnings.filterwarnings('ignore')
import numpy
import numpy as np
import sympy
import sympy as sp
import mpmath
import mpmath as mp
mpmath.mp.dps = 64
from mathtools import *
from mathtools_ext import *
from mathtools_chen_alg import *
from mathtools_chen_comb import *
from mathtools_chen_geom import *
from mathtools_chen_nt import *
from fractions import Fraction
from collections import Counter, defaultdict
from functools import reduce
from math import gcd, factorial, comb, sqrt, log, ceil, floor, pi, e
from itertools import combinations, permutations, product, chain
try:
    import pulp
    _orig_solve = pulp.LpProblem.solve
    def _quiet_solve(self, solver=None, **kwargs):
        solver = solver or pulp.GLPK_CMD(msg=0)
        if hasattr(solver, 'msg'): solver.msg = 0
        return _orig_solve(self, solver, **kwargs)
    pulp.LpProblem.solve = _quiet_solve
except: pass
try:
    import cvxpy as cp
    _orig_cp_solve = cp.Problem.solve
    def _quiet_cp_solve(self, *args, **kwargs):
        kwargs.setdefault('verbose', False)
        return _orig_cp_solve(self, *args, **kwargs)
    cp.Problem.solve = _quiet_cp_solve
except: pass
sys.set_int_max_str_digits(100000)
sys.setrecursionlimit(10000)
from sympy.ntheory.modular import crt as _crt
sympy.crt = _crt
from sympy.ntheory.residue_ntheory import n_order as _n_order
sympy.norder = _n_order
sympy.valuation = lambda n, p: sympy.multiplicity(p, n)
def _stirling(n, k, kind=2, signed=False):
    from sympy.functions.combinatorial.numbers import stirling as _s
    return _s(n, k, kind=kind, signed=signed)
sympy.stirling = _stirling
sympy.stirling2 = lambda n, k: _stirling(n, k, kind=2)
sympy.stirling1 = lambda n, k, signed=False: _stirling(n, k, kind=1, signed=signed)
from sympy.functions.combinatorial.numbers import reduced_totient as _rt
sympy.carmichael = _rt
import types as _types
_ntheory_mod = sys.modules.get('sympy.ntheory')
if _ntheory_mod and not hasattr(_ntheory_mod, 'carmichael'):
    _ntheory_mod.carmichael = _rt
_mpl = _types.ModuleType('matplotlib')
_pyplot = _types.ModuleType('matplotlib.pyplot')
_noop = lambda *a, **kw: None
for _n in ['plot','show','figure','subplot','xlabel','ylabel','title','legend','grid','savefig','bar','hist','scatter','tight_layout','subplots']:
    setattr(_pyplot, _n, _noop)
_mpl.pyplot = _pyplot
sys.modules['matplotlib'] = _mpl
sys.modules['matplotlib.pyplot'] = _pyplot
import math as _math
def _integer_kth_root(n, k):
    if n < 0: raise ValueError("n must be non-negative")
    if n == 0: return 0
    if k == 1: return n
    if k == 2: return _math.isqrt(n)
    guess = int(round(n ** (1.0/k))) if n.bit_length() < 1024 else 2**(n.bit_length()//k)
    while True:
        g2 = ((k-1)*guess + n//(guess**(k-1))) // k
        if g2 >= guess: break
        guess = g2
    return guess
import builtins
builtins._integer_kth_root = _integer_kth_root
"""


# In[ ]:


class CFG:

    system_prompt = (
        'You are a world-class International Mathematical Olympiad (IMO) competitor. '
        'The final answer must be a non-negative integer between 0 and 99999. '
        'You must place the final integer answer inside \\boxed{}.'
    )

    tool_prompt = (
        'Use this tool to execute Python code. '
        'The environment is a stateful Jupyter notebook. '
        'You must use print() to output results.'
    )

    preference_prompt = (
        'You have access to `math`, `numpy` and `sympy` to solve the problem.'
    )

    served_model_name = 'sft'
    model_path = os.environ.get('MODEL', 'models/base')

    kv_cache_dtype = 'fp8_e4m3'
    dtype = 'auto'

    high_problem_timeout = 900
    base_problem_timeout = 270

    notebook_limit = 17400
    server_timeout = 420

    session_timeout = 960
    jupyter_timeout = 6
    sandbox_timeout = 3

    stream_interval = 200
    context_tokens = 64768
    buffer_tokens = 512
    search_tokens = 32
    top_logprobs = 5
    batch_size = 256
    early_stop = 7
    attempts = 16
    workers = 16
    turns = 128
    seed = 1127

    gpu_memory_utilization = 0.96
    temperature = 1.0
    min_p = 0.02


class AIMO3Template:

    def __init__(self):

        pass

    def get_system_content(self, system_prompt: str, tool_config) -> SystemContent:

        sc = (
            SystemContent.new()
            .with_model_identity(system_prompt)
            .with_reasoning_effort(reasoning_effort=ReasoningEffort.HIGH)
        )
        if tool_config is not None:
            sc = sc.with_tools(tool_config)
        return sc

    def apply_chat_template(
        self, 
        system_prompt: str, 
        user_prompt: str, 
        tool_config: ToolNamespaceConfig
    ) -> list[Message]:

        system_content = self.get_system_content(system_prompt, tool_config)        
        system_message = Message.from_role_and_content(Role.SYSTEM, system_content)

        user_message = Message.from_role_and_content(Role.USER, user_prompt)

        return [system_message, user_message]


# In[ ]:


class AIMO3Sandbox:

    _port_lock = threading.Lock()
    _next_port = 50000

    @classmethod
    def _get_next_ports(cls, count: int = 5) -> list[int]:

        with cls._port_lock:
            ports = list(range(cls._next_port, cls._next_port + count))
            cls._next_port += count

            return ports

    def __init__(self, timeout: float):

        self._default_timeout = timeout
        self._owns_kernel = False
        self._client = None
        self._km = None
        
        ports = self._get_next_ports(5)

        env = os.environ.copy()
        env['PYDEVD_DISABLE_FILE_VALIDATION'] = '1'
        env['PYDEVD_WARN_EVALUATION_TIMEOUT'] = '0'
        env['JUPYTER_PLATFORM_DIRS'] = '1'
        env['PYTHONWARNINGS'] = 'ignore'
        env['MPLBACKEND'] = 'Agg'

        self._km = KernelManager()
        self._km.shell_port = ports[0]
        self._km.iopub_port = ports[1]
        self._km.stdin_port = ports[2]
        self._km.hb_port = ports[3]
        self._km.control_port = ports[4]

        self._km.start_kernel(env=env, extra_arguments=['--Application.log_level=CRITICAL'])

        self._client = self._km.blocking_client()
        self._client.start_channels()
        self._client.wait_for_ready(timeout=self._default_timeout)
        self._owns_kernel = True

        self.execute(JUPYTER_INIT_CODE)

    def _format_error(self, traceback: list[str]) -> str:

        clean_lines = []

        for frame in traceback:
            clean_frame = re.sub(r'\x1b\[[0-9;]*m', '', frame)

            if 'File "' in clean_frame and 'ipython-input' not in clean_frame:
                continue

            clean_lines.append(clean_frame)

        return ''.join(clean_lines)

    def execute(self, code: str, timeout: float | None = None) -> str:

        client = self._client
        effective_timeout = timeout or self._default_timeout
        
        msg_id = client.execute(
            code, 
            store_history=True, 
            allow_stdin=False, 
            stop_on_error=False
        )

        stdout_parts = []
        stderr_parts = []
        
        start_time = time.time()

        while True:
            elapsed = time.time() - start_time

            if elapsed > effective_timeout:
                self._km.interrupt_kernel()

                return f'[ERROR] Execution timed out after {effective_timeout} seconds'

            try:
                msg = client.get_iopub_msg(timeout=1.0)

            except queue.Empty:
                continue

            if msg.get('parent_header', {}).get('msg_id') != msg_id:
                continue

            msg_type = msg.get('msg_type')
            content = msg.get('content', {})

            if msg_type == 'stream':
                text = content.get('text', '')

                if content.get('name') == 'stdout':
                    stdout_parts.append(text)

                else:
                    stderr_parts.append(text)

            elif msg_type == 'error':
                traceback_list = content.get('traceback', [])

                stderr_parts.append(self._format_error(traceback_list))

            elif msg_type in {'execute_result', 'display_data'}:
                data = content.get('data', {})
                text = data.get('text/plain')

                if text:
                    stdout_parts.append(text if text.endswith('\n') else f'{text}\n')

            elif msg_type == 'status':
                if content.get('execution_state') == 'idle':
                    break

        stdout = ''.join(stdout_parts)
        stderr = ''.join(stderr_parts)

        if stderr:
            return f'{stdout.rstrip()}\n{stderr}' if stdout else stderr

        return stdout if stdout.strip() else '[WARN] No output. Use print() to see results.'

    def close(self):

        import logging
        jc_logger = logging.getLogger('jupyter_client')
        prev_level = jc_logger.level
        jc_logger.setLevel(logging.CRITICAL + 1)

        with contextlib.suppress(Exception):
            if self._client:
                self._client.stop_channels()

        if self._owns_kernel and self._km is not None:
            with contextlib.suppress(Exception):
                self._km.shutdown_kernel(now=True)

            with contextlib.suppress(Exception):
                self._km.cleanup_resources()

        jc_logger.setLevel(prev_level)

    def reset(self):
        
        self.execute(
            '%reset -f\n' + JUPYTER_INIT_CODE,
            timeout=30
        )

    def __del__(self):

        self.close()


# In[ ]:


class AIMO3Tool:

    def __init__(self, local_jupyter_timeout: float, tool_prompt: str, sandbox=None):

        self._local_jupyter_timeout = local_jupyter_timeout
        self._tool_prompt = tool_prompt
        self._jupyter_session = sandbox
        
        self._owns_session = sandbox is None
        
        self._execution_lock = threading.Lock()
        self._init_lock = threading.Lock()

    def _ensure_session(self):

        if self._jupyter_session is None:
            with self._init_lock:
                if self._jupyter_session is None:
                    self._jupyter_session = AIMO3Sandbox(timeout=self._local_jupyter_timeout)

    def _ensure_last_print(self, code: str) -> str:

        lines = code.strip().split('\n')

        if not lines:
            return code

        last_line = lines[-1].strip()

        if 'print' in last_line or 'import' in last_line:
            return code

        if not last_line:
            return code

        if last_line.startswith('#'):
            return code

        lines[-1] = 'print(' + last_line + ')'

        return '\n'.join(lines)

    @property
    def instruction(self) -> str:

        return self._tool_prompt

    @property
    def tool_config(self) -> ToolNamespaceConfig:

        return ToolNamespaceConfig(
            name='python', 
            description=self.instruction, 
            tools=[]
        )

    def _make_response(self, output: str, channel: str | None = None) -> Message:

        content = TextContent(text=output)
        author = Author(role=Role.TOOL, name='python')
        message = Message(author=author, content=[content]).with_recipient('assistant')

        if channel:
            message = message.with_channel(channel)

        return message

    def process_sync_plus(self, message: Message) -> list[Message]:

        self._ensure_session()
        raw_script = message.content[0].text
        final_script = self._ensure_last_print(raw_script)

        with self._execution_lock:
            try:
                output = self._jupyter_session.execute(final_script)

            except TimeoutError as exc:
                output = f'[ERROR] {exc}'

        return [self._make_response(output, channel=message.channel)]


# In[ ]:


class AIMO3Solver:

    def __init__(self, cfg, port: int = 8000):
    
        self.cfg = cfg
        self.port = port
        self.base_url = f'http://0.0.0.0:{port}/v1'
        self.api_key = 'sk-local'
        self.template = AIMO3Template()
        self.encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
        self.stop_token_ids = self.encoding.stop_tokens_for_assistant_actions()
    
        self._preload_model_weights()
        
        self.server_process = self._start_server()
    
        self.client = OpenAI(
            base_url=self.base_url, 
            api_key=self.api_key, 
            timeout=self.cfg.session_timeout
        )
    
        self._wait_for_server()
        self._initialize_kernels()
    
        self.notebook_start_time = time.time()
        self.problems_remaining = 50 if os.getenv('KAGGLE_IS_COMPETITION_RERUN') else 10
        self.problem_results = []
        self.results_log = []
        self.solve_history = []
        self.total_count = 0
        self.traces_dir = os.path.join(os.environ.get('KAGGLE_WORKING', '/kaggle/working'), 'traces')
        os.makedirs(self.traces_dir, exist_ok=True)
    
    def _preload_model_weights(self) -> None:
    
        print(f'Loading model weights from {self.cfg.model_path} into OS Page Cache...')
        start_time = time.time()
        
        files_to_load = []
        total_size = 0
    
        for root, _, files in os.walk(self.cfg.model_path):
            for file_name in files:
                file_path = os.path.join(root, file_name)
    
                if os.path.isfile(file_path):
                    files_to_load.append(file_path)
                    total_size += os.path.getsize(file_path)
    
        def _read_file(path: str) -> None:
    
            with open(path, 'rb') as file_object:
                while file_object.read(1024 * 1024 * 1024):
                    pass
    
        with ThreadPoolExecutor(max_workers=self.cfg.workers) as executor:
            list(executor.map(_read_file, files_to_load))
    
        elapsed = time.time() - start_time
        print(f'Processed {len(files_to_load)} files ({total_size / 1e9:.2f} GB) in {elapsed:.2f} seconds.\n')
    
    def _start_server(self) -> subprocess.Popen:
    
        cmd = [
            sys.executable, 
            '-m', 
            'vllm.entrypoints.openai.api_server', 
            '--seed', 
            str(self.cfg.seed), 
            '--model', 
            self.cfg.model_path, 
            '--served-model-name', 
            self.cfg.served_model_name, 
            '--tensor-parallel-size', 
            '1', 
            '--max-num-seqs', 
            str(self.cfg.batch_size), 
            '--gpu-memory-utilization', 
            str(self.cfg.gpu_memory_utilization), 
            '--host', 
            '0.0.0.0', 
            '--port', 
            str(self.port), 
            '--dtype', 
            self.cfg.dtype, 
            '--kv-cache-dtype', 
            self.cfg.kv_cache_dtype, 
            '--max-model-len', 
            str(self.cfg.context_tokens), 
            '--stream-interval', 
            str(self.cfg.stream_interval), 
            '--async-scheduling', 
            '--disable-log-stats',
            '--enable-prefix-caching',
        ]
        if not os.environ.get('SKIP_LORA'):
            cmd += [
                '--enable-lora',
                '--max-lora-rank', '16',
                '--lora-modules', f'sft={os.environ.get("LORA_PATH", "output/checkpoint")}',
            ]
    
        self.log_file = open('vllm_server.log', 'w')
    
        return subprocess.Popen(
            cmd, 
            stdout=self.log_file, 
            stderr=subprocess.STDOUT, 
            start_new_session=True
        )
    
    def _wait_for_server(self):
    
        print('Waiting for vLLM server...')
        start_time = time.time()
    
        for _ in range(self.cfg.server_timeout):
            return_code = self.server_process.poll()
    
            if return_code is not None:
                self.log_file.flush()
    
                with open('vllm_server.log', 'r') as log_file:
                    logs = log_file.read()
    
                raise RuntimeError(f'Server died with code {return_code}. Full logs:\n{logs}\n')
    
            try:
                self.client.models.list()
                elapsed = time.time() - start_time
                print(f'Server is ready (took {elapsed:.2f} seconds).\n')
    
                return
    
            except Exception:
                time.sleep(1)
    
        raise RuntimeError('Server failed to start (timeout).\n')
    
    def _initialize_kernels(self) -> None:

        self.sandbox_pool = queue.Queue()
        if os.environ.get('SKIP_TOOLS'):
            print('SKIP_TOOLS: skipping Jupyter kernel initialization.\n')
            return

        print(f'Initializing {self.cfg.workers} persistent Jupyter kernels...')
        start_time = time.time()

        def _create_sandbox():

            return AIMO3Sandbox(timeout=self.cfg.jupyter_timeout)

        with ThreadPoolExecutor(max_workers=self.cfg.workers) as executor:
            futures = [executor.submit(_create_sandbox) for _ in range(self.cfg.workers)]

            for future in as_completed(futures):
                self.sandbox_pool.put(future.result())

        elapsed = time.time() - start_time
        print(f'Kernels initialized in {elapsed:.2f} seconds.\n')
    
    def _scan_for_answer(self, text: str) -> int | None:
        
        pattern = r'\\boxed\s*\{\s*([0-9,]+)\s*\}'
        matches = re.findall(pattern, text)
    
        if matches:
            try:
                clean_value = matches[-1].replace(',', '')
                value = int(clean_value)
    
                if 0 <= value <= 99999:
                    return value
    
            except ValueError:
                pass
                
        pattern = r'final\s+answer\s+is\s*([0-9,]+)'
        matches = re.findall(pattern, text, re.IGNORECASE)
    
        if matches:
            try:
                clean_value = matches[-1].replace(',', '')
                value = int(clean_value)
    
                if 0 <= value <= 99999:
                    return value
    
            except ValueError:
                pass
    
        return None
    
    def _compute_mean_entropy(self, logprobs_buffer: list) -> float:
    
        if not logprobs_buffer:
            return float('inf')
    
        total_entropy = 0.0
        token_count = 0
    
        for top_logprobs_dict in logprobs_buffer:
            
            if not isinstance(top_logprobs_dict, dict):
                continue
            
            if not top_logprobs_dict:
                continue
            
            token_entropy = 0.0
            
            for token_str, log_prob in top_logprobs_dict.items():
                prob = math.exp(log_prob)
                
                if prob > 0:
                    token_entropy -= prob * math.log2(prob)
            
            total_entropy += token_entropy
            token_count += 1
    
        if token_count == 0:
            return float('inf')
    
        return total_entropy / token_count
    
    def _process_attempt(
        self, 
        problem: str, 
        system_prompt: str, 
        attempt_index: int, 
        stop_event: threading.Event, 
        deadline: float
    ) -> dict:
    
        label = f'a{attempt_index}'
        short = f'a{attempt_index}'

        if stop_event.is_set() or time.time() > deadline:
            return {
                'Attempt': attempt_index + 1, 
                'Label': label,
                'Answer': None, 
                'Python Calls': 0, 
                'Python Errors': 0, 
                'Response Length': 0, 
                'Entropy': float('inf'),
                'End': 'skipped',
            }
    
        local_tool = None
        sandbox = None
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
    
        skip_tools = bool(os.environ.get('SKIP_TOOLS'))
        try:
            sandbox = None
            local_tool = None
            if not skip_tools:
                sandbox = self.sandbox_pool.get(timeout=self.cfg.sandbox_timeout)
                local_tool = AIMO3Tool(
                    local_jupyter_timeout=self.cfg.jupyter_timeout,
                    tool_prompt=self.cfg.tool_prompt,
                    sandbox=sandbox
                )

            encoding = self.encoding
            tool_config = local_tool.tool_config if local_tool else None
            messages = self.template.apply_chat_template(
                system_prompt,
                problem,
                tool_config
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
    
                stream = self.client.completions.create(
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
                            
                            if chunk_logprobs is not None:
                                if chunk_logprobs.top_logprobs:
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
                    'role': 'assistant',
                    'text': assistant_text,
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
                    t0 = time.time()
                    tool_responses = local_tool.process_sync_plus(last_message)
                    tool_elapsed = time.time() - t0
                    tool_time_total += tool_elapsed

                    response_text = tool_responses[0].content[0].text

                    trace_turns.append({
                        'role': 'tool',
                        'text': response_text,
                        'time_s': round(tool_elapsed, 3),
                    })

                    if response_text.startswith('[ERROR]') or 'Traceback' in response_text or 'Error:' in response_text:
                        python_errors += 1

                    conversation.messages.extend(tool_responses)
                elif last_message.recipient == 'python' and local_tool is None:
                    # Tools disabled — inject error response so model continues without code
                    from openai_harmony import Content as _Content
                    err_msg = Message.from_role_and_content(
                        Role.TOOL,
                        _Content.new().with_text('[Python tool is not available. Solve analytically.]'),
                    )
                    err_msg._author = Author(name='python')
                    conversation.messages.append(err_msg)
    
        except Exception as exc:
            python_errors += 1
            end_reason = 'exception'
            print(f'[{label}] EXCEPTION: {type(exc).__name__}: {exc}')
    
        finally:
            if sandbox is not None:
                try:
                    sandbox.reset()
                    self.sandbox_pool.put(sandbox)
                except Exception:
                    try:
                        sandbox.close()
                    except Exception:
                        pass
                    try:
                        self.sandbox_pool.put(AIMO3Sandbox(timeout=self.cfg.jupyter_timeout))
                    except Exception:
                        pass
    
        mean_entropy = self._compute_mean_entropy(logprobs_buffer)
        elapsed = time.time() - attempt_start

        print(
            f'[{label}] done: {python_calls} tools ({tool_time_total:.0f}s), '
            f'ans={final_answer}, ent={mean_entropy:.3f}, '
            f'tok={total_tokens}, end={end_reason}'
        )

        # Save trace
        if not os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
            try:
                problem_hash = hashlib.md5(problem.encode()).hexdigest()[:8]
                trace_path = os.path.join(
                    self.traces_dir,
                    f'p{self.total_count}_{problem_hash}_a{attempt_index}.json'
                )
                trace = {
                    'problem': problem,
                    'problem_index': self.total_count,
                    'attempt': attempt_index,
                    'label': label,
                    'answer': final_answer,
                    'end_reason': end_reason,
                    'total_tokens': total_tokens,
                    'total_time_s': round(elapsed, 3),
                    'tool_time_s': round(tool_time_total, 3),
                    'python_calls': python_calls,
                    'python_errors': python_errors,
                    'entropy': round(mean_entropy, 4) if mean_entropy != float('inf') else None,
                    'turns': trace_turns,
                }
                with open(trace_path, 'w') as f:
                    json.dump(trace, f, ensure_ascii=False)
            except Exception:
                pass
    
        return {
            'Attempt': attempt_index + 1, 
            'Label': label,
            'Response Length': total_tokens, 
            'Python Calls': python_calls, 
            'Python Errors': python_errors, 
            'Entropy': mean_entropy, 
            'Answer': final_answer,
            'End': end_reason,
        }
    
    def _select_answer(self, detailed_results: list) -> int:

        answer_weights = defaultdict(float)
        answer_votes = defaultdict(int)

        for result in detailed_results:
            answer = result['Answer']
            entropy = result['Entropy']
            
            if answer is not None:
                weight = 1.0 / max(entropy, 1e-9)
                
                answer_weights[answer] += weight
                answer_votes[answer] += 1

        scored_answers = []

        for answer, total_weight in answer_weights.items():
            scored_answers.append({
                'answer': answer, 
                'votes': answer_votes[answer], 
                'score': total_weight
            })

        scored_answers.sort(key=lambda x: x['score'], reverse=True)

        vote_data = []

        for item in scored_answers:
            vote_data.append((
                item['answer'], 
                item['votes'], 
                item['score']
            ))

        vote_dataframe = pd.DataFrame(
            vote_data, 
            columns=['Answer', 'Votes', 'Score']
        )

        vote_dataframe = vote_dataframe.round({'Score': 3})
        _display(vote_dataframe)
        
        if not scored_answers:
            print('\nFinal Answer: 0\n')
            return 0

        final_answer = scored_answers[0]['answer']    
        print(f'\nFinal Answer: {final_answer}\n')

        return final_answer
    
    def solve_problem(self, problem: str) -> int:
    
        print(f'\nProblem: {problem}\n')
        
        if os.environ.get('SKIP_TOOLS'):
            user_input = f'{problem}\n\nPlease reason step by step. Return only the verified final answer in \\boxed{{}}. Never guess.'
        else:
            user_input = f'{problem} {self.cfg.preference_prompt}'
    
        elapsed_global = time.time() - self.notebook_start_time
        time_left = self.cfg.notebook_limit - elapsed_global
        problems_left_others = max(0, self.problems_remaining - 1)
        reserved_time = problems_left_others * self.cfg.base_problem_timeout
    
        budget = time_left - reserved_time
        budget = min(budget, self.cfg.high_problem_timeout)
        budget = max(budget, self.cfg.base_problem_timeout)
    
        deadline = time.time() + budget
    
        print(f'Budget: {budget:.2f} seconds | Deadline: {deadline:.2f}\n')
    
        tasks = []
    
        for attempt_index in range(self.cfg.attempts):
            tasks.append((self.cfg.system_prompt, attempt_index))
    
        detailed_results = []
        valid_answers = []
    
        stop_event = threading.Event()
    
        executor = ThreadPoolExecutor(max_workers=self.cfg.workers)
    
        try:
            futures = []
    
            for (system_prompt, attempt_index) in tasks:
                future = executor.submit(
                    self._process_attempt, 
                    user_input, 
                    system_prompt, 
                    attempt_index, 
                    stop_event, 
                    deadline
                )
    
                futures.append(future)
    
            for future in as_completed(futures):
                try:
                    result = future.result()
                    detailed_results.append(result)
    
                    if result['Answer'] is not None:
                        valid_answers.append(result['Answer'])
    
                    counts = Counter(valid_answers).most_common(1)
    
                    if counts and counts[0][1] >= self.cfg.early_stop:
                        stop_event.set()
    
                        for f in futures:
                            f.cancel()
    
                        break
    
                except Exception as exc:
                    print(f'Future failed: {exc}')
                    continue
    
        finally:
            stop_event.set()
            executor.shutdown(wait=True, cancel_futures=True)
            
            self.total_count += 1
        self.problems_remaining = max(0, self.problems_remaining - 1)
        self.solve_history.append(time.time() - (deadline - budget))
    
        if detailed_results:
            results_dataframe = pd.DataFrame(detailed_results)
            results_dataframe['Entropy'] = results_dataframe['Entropy'].round(3)
            results_dataframe['Answer'] = results_dataframe['Answer'].astype('Int64')
            
            _display(results_dataframe)
    
        if not valid_answers:
            print('\nResult: 0\n')
    
            return 0
    
        final_answer = self._select_answer(detailed_results)

        # Track per-problem results
        inference_time = time.time() - (deadline - budget)
        total_tokens = sum(r['Response Length'] for r in detailed_results)
        correct_count = sum(1 for r in detailed_results if r['Answer'] == final_answer and r['Answer'] is not None)
        wrong_count = sum(1 for r in detailed_results if r['Answer'] is not None and r['Answer'] != final_answer)
        none_count = sum(1 for r in detailed_results if r['Answer'] is None)

        self.problem_results.append({
            'time': round(inference_time),
            'tokens': total_tokens,
            'answer': final_answer,
            'correct': correct_count,
            'wrong': wrong_count,
            'none': none_count,
            'budget': round(budget),
        })

        return final_answer
    
    def __del__(self):

        if getattr(self, 'server_process', None) is not None:
            self.server_process.terminate()
            self.server_process.wait()

        if getattr(self, 'log_file', None) is not None:
            self.log_file.close()

        if getattr(self, 'sandbox_pool', None) is not None:
            while not self.sandbox_pool.empty():
                try:
                    sb = self.sandbox_pool.get_nowait()
                    sb.close()

                except Exception:
                    pass


solver: Optional[AIMO3Solver] = None


def predict(id_: pl.DataFrame, question: pl.DataFrame, answer: Optional[pl.DataFrame] = None) -> pl.DataFrame:
    if solver is None:
        raise RuntimeError('solver is not initialized; run harness.py as __main__ or initialize solver first.')
    id_value = id_.item(0)
    question_text = question.item(0)
    gt = answer.item(0) if answer is not None else None

    problem_start = time.time()
    gc.disable()
    final_answer = solver.solve_problem(question_text)
    gc.enable()
    gc.collect()
    elapsed = time.time() - problem_start

    detailed = solver.problem_results[-1] if solver.problem_results else {}
    total_tokens = detailed.get('tokens', 0)
    correct_votes = detailed.get('correct', 0)
    wrong_votes = detailed.get('wrong', 0)
    none_votes = detailed.get('none', 0)

    status = 'N/A'
    if gt is not None:
        status = 'OK' if final_answer == gt else 'FAIL'

    solver.results_log.append({
        'id': id_value[:6] if len(id_value) > 6 else id_value,
        'time': int(elapsed),
        'tokens': total_tokens,
        'answer': final_answer,
        'gt': gt,
        'status': status,
        'correct_votes': correct_votes,
        'incorrect_votes': wrong_votes,
        'none_votes': none_votes,
    })

    correct = sum(1 for r in solver.results_log if r['status'] == 'OK')
    total = len(solver.results_log)
    print(f'\n=== Running: {correct}/{total} correct ===\n')

    return pl.DataFrame({'id': id_value, 'answer': final_answer})


# In[ ]:


def _print_summary():
    if solver is None:
        return
    log = solver.results_log
    if not log:
        return
    correct = sum(1 for r in log if r['status'] == 'OK')
    total = len(log)
    total_c = sum(r['correct_votes'] for r in log)
    total_w = sum(r['incorrect_votes'] for r in log)
    total_n = sum(r['none_votes'] for r in log)
    total_tok = sum(r['tokens'] for r in log)
    print(f'\n{"="*100}')
    print(f'  FINAL: {correct}/{total} correct | {total_c}C/{total_w}W/{total_n}N votes | {total_tok:,} total tokens')
    print(f'{"="*100}')
    print(f'| {"ID":>8} | {"Time":>6} | {"Tokens":>7} | {"Avg/Att":>7} | {"C/W/N":>7} | {"Answer":>7} | {"GT":>7} | {"Status":>6} |')
    print(f'|{"-"*10}|{"-"*8}|{"-"*9}|{"-"*9}|{"-"*9}|{"-"*9}|{"-"*9}|{"-"*8}|')

    for r in log:
        gt_str = str(r['gt']) if r['gt'] is not None else '?'
        n_attempts = r['correct_votes'] + r['incorrect_votes'] + r['none_votes']
        avg_per = r['tokens'] // max(n_attempts, 1)
        print(f'| {r["id"]:>8} | {r["time"]:>4} s | {r["tokens"]:>7} | {avg_per:>5}t | {r["correct_votes"]}/{r["incorrect_votes"]}/{r["none_votes"]:>1} | {r["answer"]:>7} | {gt_str:>7} | {r["status"]:>6} |')

    print(f'{"="*100}')
    print(f'\n--- CSV ---')
    print(f'step,id,correct,wrong,none,tokens,avg_per_attempt,elapsed')
    for r in log:
        n_attempts = r['correct_votes'] + r['incorrect_votes'] + r['none_votes']
        avg_per = r['tokens'] // max(n_attempts, 1)
        print(f'eval,{r["id"]},{r["correct_votes"]},{r["incorrect_votes"]},{r["none_votes"]},{r["tokens"]},{avg_per},{r["time"]}')
    print()


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    _configure_runtime_env()
    if set_seed is not None:
        set_seed(CFG.seed)

    solver = AIMO3Solver(CFG)

    if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
        import kaggle_evaluation.aimo_3_inference_server

        inference_server = kaggle_evaluation.aimo_3_inference_server.AIMO3InferenceServer(predict)
        inference_server.serve()
    else:
        import csv as csv_mod

        ref_path = os.environ.get('REFERENCE_CSV', 'data/reference.csv')
        with open(ref_path) as f:
            problems = list(csv_mod.DictReader(f))
        print(f'Reference CSV: {len(problems)} problems')
        for row in problems:
            pred = predict(
                pl.Series('id', [row['id']]),
                pl.Series('question', [row['problem']]),
                pl.Series('answer', [int(row['answer'])]) if row.get('answer') else None,
            )
            print(f'  -> {row["id"][:8]}: predicted {pred["answer"].item(0)}')
        _print_summary()

