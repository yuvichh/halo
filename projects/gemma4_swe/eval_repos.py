"""12 unseen multi-file Python repositories with realistic cross-module bugs.

Used exclusively for LIVE multi-turn native-tool evaluation (OpenCode-style tools:
``bash``, ``read``, ``edit``, ``grep`` via vLLM ``--tool-call-parser gemma4``).
Zero overlap with any training or RL dataset. Each repo has:
  - 2 to 4 interacting source files with realistic, non-trivial production bugs
  - Visible ``tests/test_public.py`` the agent can inspect and run via ``bash``
  - Hidden ``_hidden_tests.py`` (written ONLY at grading time after the agent finishes)
    to prevent test-gaming or hardcoding!
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RepoBugTask:
    task_id: str
    title: str
    issue: str
    files: dict[str, str]
    hidden_test_code: str


EVAL_REPOS: list[RepoBugTask] = [
    RepoBugTask(
        task_id="repo_01_rate_limiter",
        title="Sliding Window Log + Token Bucket Dual Rate Limiter",
        issue=(
            "Bug report: Our dual-layer API rate limiter in `limiter/` has three production incidents:\n"
            "1. When a request is REJECTED by the sliding-window check, it still consumes tokens from the token bucket.\n"
            "2. Requests arriving at the exact boundary `now - window_seconds` are double-counted instead of expired.\n"
            "3. `retry_after` returns negative values or 0.0 when rejected by the sliding window.\n\n"
            "Investigate the codebase, run pytest, fix the root causes across modules, and ensure all tests pass."
        ),
        files={
            "limiter/__init__.py": "from .dual import DualRateLimiter\n",
            "limiter/bucket.py": (
                "class TokenBucket:\n"
                "    def __init__(self, capacity: float, refill_rate: float, now: float = 0.0):\n"
                "        self.capacity = float(capacity)\n"
                "        self.refill_rate = float(refill_rate)\n"
                "        self.tokens = float(capacity)\n"
                "        self.last_refill = float(now)\n\n"
                "    def _refill(self, now: float) -> None:\n"
                "        elapsed = max(0.0, now - self.last_refill)\n"
                "        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)\n"
                "        self.last_refill = max(self.last_refill, now)\n\n"
                "    def check_and_consume(self, cost: float, now: float) -> tuple[bool, float]:\n"
                "        self._refill(now)\n"
                "        if self.tokens >= cost:\n"
                "            self.tokens -= cost\n"
                "            return True, 0.0\n"
                "        deficit = cost - self.tokens\n"
                "        wait = deficit / self.refill_rate if self.refill_rate > 0 else float('inf')\n"
                "        return False, wait\n"
            ),
            "limiter/window.py": (
                "from collections import deque\n\n"
                "class SlidingWindow:\n"
                "    def __init__(self, max_requests: int, window_seconds: float):\n"
                "        self.max_requests = max_requests\n"
                "        self.window_seconds = float(window_seconds)\n"
                "        self.timestamps: deque[float] = deque()\n\n"
                "    def _evict(self, now: float) -> None:\n"
                "        cutoff = now - self.window_seconds\n"
                "        # BUG: < instead of <= keeps exact-boundary expired timestamps\n"
                "        while self.timestamps and self.timestamps[0] < cutoff:\n"
                "            self.timestamps.popleft()\n\n"
                "    def allow(self, now: float) -> tuple[bool, float]:\n"
                "        self._evict(now)\n"
                "        if len(self.timestamps) < self.max_requests:\n"
                "            self.timestamps.append(now)\n"
                "            return True, 0.0\n"
                "        # BUG: wrong sign / formula for retry_after\n"
                "        return False, self.timestamps[0] - now\n"
            ),
            "limiter/dual.py": (
                "from .bucket import TokenBucket\n"
                "from .window import SlidingWindow\n\n"
                "class DualRateLimiter:\n"
                "    def __init__(self, capacity: float, refill_rate: float, max_requests: int, window_seconds: float, now: float = 0.0):\n"
                "        self.bucket = TokenBucket(capacity, refill_rate, now=now)\n"
                "        self.window = SlidingWindow(max_requests, window_seconds)\n\n"
                "    def allow(self, cost: float = 1.0, now: float = 0.0) -> tuple[bool, float]:\n"
                "        # BUG: consumes bucket BEFORE verifying sliding window permits the request\n"
                "        ok_b, wait_b = self.bucket.check_and_consume(cost, now)\n"
                "        ok_w, wait_w = self.window.allow(now)\n"
                "        if ok_b and ok_w:\n"
                "            return True, 0.0\n"
                "        return False, max(wait_b, wait_w)\n"
            ),
            "tests/test_public.py": (
                "from limiter import DualRateLimiter\n\n"
                "def test_window_rejection_does_not_drain_bucket():\n"
                "    lim = DualRateLimiter(capacity=10, refill_rate=1.0, max_requests=2, window_seconds=10.0, now=0.0)\n"
                "    assert lim.allow(cost=2.0, now=0.0) == (True, 0.0)\n"
                "    assert lim.allow(cost=2.0, now=1.0) == (True, 0.0)\n"
                "    ok, retry = lim.allow(cost=5.0, now=2.0)\n"
                "    assert not ok\n"
                "    assert retry == 8.0\n"
                "    # Bucket should still have 6.0 tokens at t=2.0 (4 spent + 2 refilled = 8.0), NOT drained by rejected cost=5\n"
                "    ok2, _ = lim.allow(cost=6.0, now=10.0)\n"
                "    assert ok2\n"
            ),
        },
        hidden_test_code=(
            "import pytest\n"
            "from limiter import DualRateLimiter\n\n"
            "def test_hidden_boundary_and_bucket_rejection_no_window_leak():\n"
            "    lim = DualRateLimiter(capacity=3, refill_rate=1.0, max_requests=2, window_seconds=5.0, now=0.0)\n"
            "    # Bucket rejects cost=5 -> window MUST NOT record a timestamp!\n"
            "    ok, wait = lim.allow(cost=5.0, now=0.0)\n"
            "    assert not ok and wait == pytest.approx(2.0)\n"
            "    assert lim.allow(cost=1.0, now=0.0) == (True, 0.0)\n"
            "    assert lim.allow(cost=1.0, now=1.0) == (True, 0.0)\n"
            "    # Exact boundary t=5.0 must evict t=0.0\n"
            "    assert lim.allow(cost=1.0, now=5.0) == (True, 0.0)\n"
            "    # At t=5.5 window is full (timestamps 1.0, 5.0), oldest expires at 6.0 -> wait 0.5\n"
            "    ok3, wait3 = lim.allow(cost=1.0, now=5.5)\n"
            "    assert not ok3 and wait3 == pytest.approx(0.5)\n"
        ),
    ),
    RepoBugTask(
        task_id="repo_02_config_merger",
        title="Layered Config Merger with Env Interpolation & Immutability",
        issue=(
            "Bug report: `cfglib` fails in three ways when merging base and override configs:\n"
            "1. Merging mutates the caller's `base` dict in-place (shared nested dicts/lists).\n"
            "2. Setting a key to `None` in `override` is silently ignored instead of clearing/overriding the base value.\n"
            "3. `${VAR:default}` interpolation fails when `default` itself contains a colon (e.g. `${URL:http://localhost:8080}`) "
            "or when an env var is unset with no default (should raise `KeyError`, currently leaves raw `${VAR}`).\n\n"
            "Fix `cfglib/` and verify with pytest."
        ),
        files={
            "cfglib/__init__.py": "from .loader import merge_and_resolve\n",
            "cfglib/merge.py": (
                "def deep_merge(base: dict, override: dict) -> dict:\n"
                "    result = base.copy()\n"
                "    for k, v in override.items():\n"
                "        if v is None:\n"
                "            continue\n"
                "        if isinstance(v, dict) and isinstance(result.get(k), dict):\n"
                "            result[k] = deep_merge(result[k], v)\n"
                "        else:\n"
                "            result[k] = v\n"
                "    return result\n"
            ),
            "cfglib/interp.py": (
                "import re\n\n"
                "_PATTERN = re.compile(r'\\$\\{([^}]+)\\}')\n\n"
                "def resolve_vars(obj, env: dict[str, str]):\n"
                "    if isinstance(obj, dict):\n"
                "        return {k: resolve_vars(v, env) for k, v in obj.items()}\n"
                "    if isinstance(obj, list):\n"
                "        return [resolve_vars(x, env) for x in obj]\n"
                "    if isinstance(obj, str):\n"
                "        def repl(m):\n"
                "            expr = m.group(1)\n"
                "            if ':' in expr:\n"
                "                name, default = expr.split(':')\n"
                "                return env.get(name, default)\n"
                "            return env.get(expr, m.group(0))\n"
                "        return _PATTERN.sub(repl, obj)\n"
                "    return obj\n"
            ),
            "cfglib/loader.py": (
                "from .merge import deep_merge\n"
                "from .interp import resolve_vars\n\n"
                "def merge_and_resolve(base: dict, override: dict, env: dict[str, str]) -> dict:\n"
                "    merged = deep_merge(base, override)\n"
                "    return resolve_vars(merged, env)\n"
            ),
            "tests/test_public.py": (
                "import pytest\n"
                "from cfglib import merge_and_resolve\n\n"
                "def test_colon_in_default_and_none_override():\n"
                "    base = {'db': {'url': '${DB_URL:postgres://localhost:5432/app}', 'tags': ['a']}, 'debug': True}\n"
                "    override = {'debug': None}\n"
                "    out = merge_and_resolve(base, override, env={})\n"
                "    assert out['db']['url'] == 'postgres://localhost:5432/app'\n"
                "    assert out['debug'] is None\n"
                "    out['db']['tags'].append('mutated')\n"
                "    assert base['db']['tags'] == ['a']\n"
            ),
        },
        hidden_test_code=(
            "import pytest\n"
            "from cfglib import merge_and_resolve\n\n"
            "def test_hidden_missing_var_and_empty_env():\n"
            "    base = {'nested': {'a': 1, 'b': {'x': [1, 2]}}, 'token': '${API_TOKEN}'}\n"
            "    override = {'nested': {'b': {'y': '${HOST:http://127.0.0.1:9000}'}}}\n"
            "    with pytest.raises(KeyError):\n"
            "        merge_and_resolve(base, override, env={})\n"
            "    res = merge_and_resolve(base, override, env={'API_TOKEN': 'sec'})\n"
            "    assert res['token'] == 'sec'\n"
            "    assert res['nested']['b']['y'] == 'http://127.0.0.1:9000'\n"
            "    res['nested']['b']['x'].append(99)\n"
            "    assert base['nested']['b']['x'] == [1, 2]\n"
            "    # Empty string env var should override default (not treat '' as missing)\n"
            "    res2 = merge_and_resolve({'k': '${EMPTY:fallback}'}, {}, env={'EMPTY': ''})\n"
            "    assert res2['k'] == ''\n"
        ),
    ),
    RepoBugTask(
        task_id="repo_03_dag_runner",
        title="Topological Task Graph Executor with Cycle & Failure Propagation",
        issue=(
            "Bug report: `taskgraph` has critical scheduling bugs:\n"
            "1. When a graph contains a cycle, `run_all` silently skips the cyclic nodes instead of raising `CycleError`.\n"
            "2. If a task depends on a FAILED upstream task, `run_all` still executes it instead of marking it `'skipped'`.\n"
            "3. Tie-breaking between ready tasks is non-deterministic; ready tasks must execute in lexicographical task-id order.\n\n"
            "Inspect `taskgraph/`, fix the bugs, and verify with pytest."
        ),
        files={
            "taskgraph/__init__.py": "from .engine import TaskGraph, CycleError\n",
            "taskgraph/errors.py": "class CycleError(ValueError):\n    pass\n",
            "taskgraph/engine.py": (
                "from collections import deque\n"
                "from .errors import CycleError\n\n"
                "class TaskGraph:\n"
                "    def __init__(self):\n"
                "        self.tasks = {}\n"
                "        self.deps = {}\n\n"
                "    def add_task(self, name: str, fn, depends_on=()):\n"
                "        self.tasks[name] = fn\n"
                "        self.deps[name] = list(depends_on)\n\n"
                "    def run_all(self) -> dict[str, tuple[str, object]]:\n"
                "        indeg = {n: len(self.deps[n]) for n in self.tasks}\n"
                "        children = {n: [] for n in self.tasks}\n"
                "        for n, ds in self.deps.items():\n"
                "            for d in ds:\n"
                "                children[d].append(n)\n"
                "        q = deque(n for n, deg in indeg.items() if deg == 0)\n"
                "        results = {}\n"
                "        while q:\n"
                "            cur = q.popleft()\n"
                "            try:\n"
                "                val = self.tasks[cur]()\n"
                "                results[cur] = ('ok', val)\n"
                "            except Exception as e:\n"
                "                results[cur] = ('failed', e)\n"
                "            for ch in children[cur]:\n"
                "                indeg[ch] -= 1\n"
                "                if indeg[ch] == 0:\n"
                "                    q.append(ch)\n"
                "        return results\n"
            ),
            "tests/test_public.py": (
                "import pytest\n"
                "from taskgraph import TaskGraph, CycleError\n\n"
                "def test_cycle_raises():\n"
                "    g = TaskGraph()\n"
                "    g.add_task('a', lambda: 1, depends_on=['b'])\n"
                "    g.add_task('b', lambda: 2, depends_on=['a'])\n"
                "    with pytest.raises(CycleError):\n"
                "        g.run_all()\n\n"
                "def test_downstream_skipped_on_failure():\n"
                "    ran = []\n"
                "    g = TaskGraph()\n"
                "    g.add_task('a', lambda: (_ for _ in ()).throw(RuntimeError('boom')))\n"
                "    g.add_task('b', lambda: ran.append('b'), depends_on=['a'])\n"
                "    g.add_task('c', lambda: ran.append('c'), depends_on=['b'])\n"
                "    res = g.run_all()\n"
                "    assert res['a'][0] == 'failed'\n"
                "    assert res['b'][0] == 'skipped'\n"
                "    assert res['c'][0] == 'skipped'\n"
                "    assert ran == []\n"
            ),
        },
        hidden_test_code=(
            "import pytest\n"
            "from taskgraph import TaskGraph, CycleError\n\n"
            "def test_hidden_lexicographic_order_and_diamond():\n"
            "    order = []\n"
            "    g = TaskGraph()\n"
            "    g.add_task('z', lambda: order.append('z') or 1)\n"
            "    g.add_task('a', lambda: order.append('a') or 2)\n"
            "    g.add_task('m', lambda: order.append('m') or 3, depends_on=['a'])\n"
            "    g.add_task('b', lambda: order.append('b') or 4, depends_on=['a'])\n"
            "    res = g.run_all()\n"
            "    assert order == ['a', 'b', 'm', 'z']\n"
            "    assert all(st == 'ok' for st, _ in res.values())\n\n"
            "def test_hidden_partial_cycle_raises_before_side_effects():\n"
            "    ran = []\n"
            "    g = TaskGraph()\n"
            "    g.add_task('root', lambda: ran.append('root'))\n"
            "    g.add_task('x', lambda: 1, depends_on=['root', 'y'])\n"
            "    g.add_task('y', lambda: 2, depends_on=['x'])\n"
            "    with pytest.raises(CycleError):\n"
            "        g.run_all()\n"
            "    assert ran == []\n"
        ),
    ),
    RepoBugTask(
        task_id="repo_04_csv_ledger",
        title="Financial Ledger Reconciler with Decimal Precision & Refunds",
        issue=(
            "Bug report: `reconciler/` produces wrong settlement totals:\n"
            "1. Floating-point addition causes penny drift on multi-line settlements (must use exact `Decimal` with `ROUND_HALF_UP` to 2 decimal places).\n"
            "2. Refund lines (`type='refund'`) with negative amounts are subtracted TWICE (negating an already-negative amount adds money!).\n"
            "3. Duplicate `tx_id` rows are summed twice instead of deduplicated (keep first occurrence only).\n\n"
            "Fix `reconciler/` and pass pytest."
        ),
        files={
            "reconciler/__init__.py": "from .engine import reconcile_accounts\n",
            "reconciler/parser.py": (
                "import csv\n"
                "from io import StringIO\n\n"
                "def parse_rows(csv_text: str) -> list[dict]:\n"
                "    reader = csv.DictReader(StringIO(csv_text.strip()))\n"
                "    return [dict(r) for r in reader]\n"
            ),
            "reconciler/engine.py": (
                "from .parser import parse_rows\n\n"
                "def reconcile_accounts(csv_text: str) -> dict[str, str]:\n"
                "    totals: dict[str, float] = {}\n"
                "    for row in parse_rows(csv_text):\n"
                "        acct = row['account'].strip()\n"
                "        amt = float(row['amount'])\n"
                "        kind = row['type'].strip().lower()\n"
                "        if kind == 'refund':\n"
                "            amt = -amt\n"
                "        totals[acct] = totals.get(acct, 0.0) + amt\n"
                "    return {k: f'{v:.2f}' for k, v in sorted(totals.items())}\n"
            ),
            "tests/test_public.py": (
                "from reconciler import reconcile_accounts\n\n"
                "def test_basic_reconcile():\n"
                "    data = (\n"
                "        'tx_id,account,type,amount\\n'\n"
                "        't1,acme,charge,10.10\\n'\n"
                "        't2,acme,charge,0.20\\n'\n"
                "        't2,acme,charge,0.20\\n'\n"
                "        't3,acme,refund,-3.30\\n'\n"
                "    )\n"
                "    assert reconcile_accounts(data) == {'acme': '7.00'}\n"
            ),
        },
        hidden_test_code=(
            "from reconciler import reconcile_accounts\n\n"
            "def test_hidden_decimal_rounding_and_positive_refund():\n"
            "    data = (\n"
            "        'tx_id,account,type,amount\\n'\n"
            "        '1,a,charge,0.105\\n'\n"
            "        '2,a,charge,0.105\\n'\n"
            "        '3,a,charge,0.105\\n'\n"
            "        '4,a,refund,0.015\\n'\n"
            "        '5,b,charge,1000000000000.01\\n'\n"
            "        '6,b,charge,0.02\\n'\n"
            "        '6,b,charge,999.99\\n'\n"
            "        '7,b,refund,-0.03\\n'\n"
            "    )\n"
            "    out = reconcile_accounts(data)\n"
            "    assert out == {'a': '0.30', 'b': '1000000000000.00'}\n"
        ),
    ),
    RepoBugTask(
        task_id="repo_05_trie_router",
        title="HTTP Path Router with Param Precedence & Wildcards",
        issue=(
            "Bug report: `router/` misroutes HTTP paths:\n"
            "1. Static segments must ALWAYS take precedence over `:param` segments, which must take precedence over `*wildcard` segments regardless of registration order.\n"
            "2. Trailing slashes are inconsistently matched (`/users/42/` fails to match `/users/:id`).\n"
            "3. When a deeper static path fails to match, the router does not backtrack to a sibling `:param` or `*wildcard` branch!\n\n"
            "Fix `router/` and verify with pytest."
        ),
        files={
            "router/__init__.py": "from .trie import Router\n",
            "router/trie.py": (
                "class _Node:\n"
                "    def __init__(self):\n"
                "        self.static = {}\n"
                "        self.param_name = None\n"
                "        self.param_child = None\n"
                "        self.wild_name = None\n"
                "        self.wild_child = None\n"
                "        self.handler = None\n\n"
                "class Router:\n"
                "    def __init__(self):\n"
                "        self.root = _Node()\n\n"
                "    def add(self, pattern: str, handler: str) -> None:\n"
                "        node = self.root\n"
                "        for part in [p for p in pattern.split('/') if p]:\n"
                "            if part.startswith(':'):\n"
                "                if node.param_child is None:\n"
                "                    node.param_child = _Node()\n"
                "                    node.param_name = part[1:]\n"
                "                node = node.param_child\n"
                "            elif part.startswith('*'):\n"
                "                if node.wild_child is None:\n"
                "                    node.wild_child = _Node()\n"
                "                    node.wild_name = part[1:]\n"
                "                node = node.wild_child\n"
                "                break\n"
                "            else:\n"
                "                node = node.static.setdefault(part, _Node())\n"
                "        node.handler = handler\n\n"
                "    def match(self, path: str):\n"
                "        parts = path.strip('/').split('/') if path != '/' else []\n"
                "        node = self.root\n"
                "        params = {}\n"
                "        for i, p in enumerate(parts):\n"
                "            if p in node.static:\n"
                "                node = node.static[p]\n"
                "            elif node.param_child is not None:\n"
                "                params[node.param_name] = p\n"
                "                node = node.param_child\n"
                "            elif node.wild_child is not None:\n"
                "                params[node.wild_name] = '/'.join(parts[i:])\n"
                "                return node.wild_child.handler, params\n"
                "            else:\n"
                "                return None, {}\n"
                "        if node.handler is None:\n"
                "            return None, {}\n"
                "        return node.handler, params\n"
            ),
            "tests/test_public.py": (
                "from router import Router\n\n"
                "def test_backtracking_from_static_to_param():\n"
                "    r = Router()\n"
                "    r.add('/users/:id/posts', 'user_posts')\n"
                "    r.add('/users/admin/settings', 'admin_settings')\n"
                "    assert r.match('/users/admin/settings') == ('admin_settings', {})\n"
                "    assert r.match('/users/admin/posts') == ('user_posts', {'id': 'admin'})\n"
            ),
        },
        hidden_test_code=(
            "from router import Router\n\n"
            "def test_hidden_precedence_wildcard_and_slashes():\n"
            "    r = Router()\n"
            "    r.add('/files/*rest', 'catch_all')\n"
            "    r.add('/files/:bucket/meta', 'bucket_meta')\n"
            "    r.add('/files/public/index', 'public_index')\n"
            "    assert r.match('/files/public/index/') == ('public_index', {})\n"
            "    assert r.match('/files/public/meta/') == ('bucket_meta', {'bucket': 'public'})\n"
            "    assert r.match('/files/public/a/b/c') == ('catch_all', {'rest': 'public/a/b/c'})\n"
            "    assert r.match('/') == (None, {})\n"
            "    r.add('/', 'home')\n"
            "    assert r.match('/') == ('home', {})\n"
        ),
    ),
    RepoBugTask(
        task_id="repo_06_semver_solver",
        title="SemVer Range Parser & Highest-Compatible Version Resolver",
        issue=(
            "Bug report: `pkgver/` has three bugs in SemVer range resolution:\n"
            "1. Caret range `^0.2.3` allows `0.3.0` (under SemVer, `^0.2.3` means `>=0.2.3, <0.3.0`, and `^0.0.3` means `>=0.0.3, <0.0.4`).\n"
            "2. Pre-release versions (e.g. `2.0.0-alpha.1`) are sorted HIGHER than release `2.0.0` and matched by `^1.0.0` or `>=1.0.0` (pre-releases must sort lower than final release and must NOT match ranges unless the comparator itself specifies a pre-release on the same major.minor.patch).\n"
            "3. Comma-separated compound constraints like `>=1.2.0, <2.0.0` fail to parse whitespace properly.\n\n"
            "Fix `pkgver/` and ensure pytest passes."
        ),
        files={
            "pkgver/__init__.py": "from .resolver import resolve_highest\n",
            "pkgver/version.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True, order=True)\n"
                "class SemVer:\n"
                "    major: int\n"
                "    minor: int\n"
                "    patch: int\n"
                "    prerelease: str = ''\n\n"
                "    @classmethod\n"
                "    def parse(cls, s: str) -> 'SemVer':\n"
                "        s = s.strip()\n"
                "        pre = ''\n"
                "        if '-' in s:\n"
                "            s, pre = s.split('-', 1)\n"
                "        parts = s.split('.')\n"
                "        return cls(int(parts[0]), int(parts[1]), int(parts[2]), pre)\n"
            ),
            "pkgver/resolver.py": (
                "from .version import SemVer\n\n"
                "def _satisfies_one(v: SemVer, spec: str) -> bool:\n"
                "    spec = spec.strip()\n"
                "    if spec.startswith('^'):\n"
                "        base = SemVer.parse(spec[1:])\n"
                "        upper = SemVer(base.major + 1, 0, 0)\n"
                "        return base <= v < upper\n"
                "    if spec.startswith('>='):\n"
                "        return v >= SemVer.parse(spec[2:])\n"
                "    if spec.startswith('<='):\n"
                "        return v <= SemVer.parse(spec[2:])\n"
                "    if spec.startswith('>'):\n"
                "        return v > SemVer.parse(spec[1:])\n"
                "    if spec.startswith('<'):\n"
                "        return v < SemVer.parse(spec[1:])\n"
                "    if spec.startswith('='):\n"
                "        return v == SemVer.parse(spec[1:])\n"
                "    return v == SemVer.parse(spec)\n\n"
                "def resolve_highest(available: list[str], constraint: str) -> str | None:\n"
                "    specs = [s for s in constraint.split(',') if s.strip()]\n"
                "    matches = []\n"
                "    for raw in available:\n"
                "        v = SemVer.parse(raw)\n"
                "        if all(_satisfies_one(v, sp) for sp in specs):\n"
                "            matches.append((v, raw))\n"
                "    if not matches:\n"
                "        return None\n"
                "    matches.sort(key=lambda x: x[0])\n"
                "    return matches[-1][1]\n"
            ),
            "tests/test_public.py": (
                "from pkgver import resolve_highest\n\n"
                "def test_caret_zero_major_and_prerelease():\n"
                "    avail = ['0.2.3', '0.2.9', '0.3.0', '1.0.0-alpha.1', '1.0.0']\n"
                "    assert resolve_highest(avail, '^0.2.3') == '0.2.9'\n"
                "    assert resolve_highest(avail, '>=0.2.0, <1.0.0') == '0.3.0'\n"
            ),
        },
        hidden_test_code=(
            "from pkgver import resolve_highest\n\n"
            "def test_hidden_zero_zero_caret_and_prerelease_opt_in():\n"
            "    avail = ['0.0.3', '0.0.4', '1.2.0-beta.2', '1.2.0-beta.10', '1.2.0', '2.0.0-rc.1']\n"
            "    assert resolve_highest(avail, '^0.0.3') == '0.0.3'\n"
            "    assert resolve_highest(avail, '^1.0.0') == '1.2.0'\n"
            "    assert resolve_highest(['1.2.0-beta.2', '1.2.0-beta.10'], '>=1.2.0-beta.1') == '1.2.0-beta.10'\n"
            "    assert resolve_highest(['2.0.0-rc.1'], '>=1.0.0') is None\n"
        ),
    ),
    RepoBugTask(
        task_id="repo_07_wal_kvstore",
        title="Write-Ahead Log Key-Value Store Recovery & Compaction",
        issue=(
            "Bug report: `waldb/` corrupts data during crash recovery and compaction:\n"
            "1. A truncated/corrupted trailing line in the WAL file crashes `open()` instead of safely discarding the torn tail.\n"
            "2. Delete tombstones are dropped during `compact()`, or keys containing newlines/colons corrupt the plain `SET:k:v` format.\n"
            "3. `compact()` overwrites the WAL file in-place (not atomic) and loses updates if value is empty string `''`.\n\n"
            "Fix `waldb/` so values/keys with arbitrary characters (newlines, colons, unicode, empty strings) survive reload, torn tails are ignored safely, and compaction is atomic."
        ),
        files={
            "waldb/__init__.py": "from .store import WalKVStore\n",
            "waldb/codec.py": (
                "def encode_record(op: str, key: str, value: str | None = None) -> str:\n"
                "    if op == 'DEL':\n"
                "        return f'DEL:{key}\\n'\n"
                "    return f'SET:{key}:{value}\\n'\n\n"
                "def decode_record(line: str):\n"
                "    parts = line.rstrip('\\n').split(':')\n"
                "    if parts[0] == 'DEL':\n"
                "        return ('DEL', parts[1], None)\n"
                "    return ('SET', parts[1], parts[2])\n"
            ),
            "waldb/store.py": (
                "from pathlib import Path\n"
                "from .codec import encode_record, decode_record\n\n"
                "class WalKVStore:\n"
                "    def __init__(self, path: str | Path):\n"
                "        self.path = Path(path)\n"
                "        self._data: dict[str, str] = {}\n"
                "        self._replay()\n\n"
                "    def _replay(self) -> None:\n"
                "        if not self.path.exists():\n"
                "            return\n"
                "        for line in self.path.read_text(encoding='utf-8').splitlines(keepends=True):\n"
                "            op, k, v = decode_record(line)\n"
                "            if op == 'SET':\n"
                "                self._data[k] = v\n"
                "            elif op == 'DEL':\n"
                "                self._data.pop(k, None)\n\n"
                "    def set(self, key: str, value: str) -> None:\n"
                "        with self.path.open('a', encoding='utf-8') as f:\n"
                "            f.write(encode_record('SET', key, value))\n"
                "        self._data[key] = value\n\n"
                "    def delete(self, key: str) -> None:\n"
                "        with self.path.open('a', encoding='utf-8') as f:\n"
                "            f.write(encode_record('DEL', key))\n"
                "        self._data.pop(key, None)\n\n"
                "    def get(self, key: str, default=None):\n"
                "        return self._data.get(key, default)\n\n"
                "    def compact(self) -> None:\n"
                "        with self.path.open('w', encoding='utf-8') as f:\n"
                "            for k, v in self._data.items():\n"
                "                if v:\n"
                "                    f.write(encode_record('SET', k, v))\n"
            ),
            "tests/test_public.py": (
                "from waldb import WalKVStore\n\n"
                "def test_special_chars_and_torn_tail(tmp_path):\n"
                "    p = tmp_path / 'data.wal'\n"
                "    db = WalKVStore(p)\n"
                "    db.set('user:1', 'line1\\nline2:ok')\n"
                "    db.set('empty', '')\n"
                "    db.delete('gone')\n"
                "    with p.open('a', encoding='utf-8') as f:\n"
                "        f.write('CORRUPTED_TORN_WRITE_NO_NEWLINE')\n"
                "    db2 = WalKVStore(p)\n"
                "    assert db2.get('user:1') == 'line1\\nline2:ok'\n"
                "    assert db2.get('empty') == ''\n"
            ),
        },
        hidden_test_code=(
            "from waldb import WalKVStore\n\n"
            "def test_hidden_compact_and_reload(tmp_path):\n"
            "    p = tmp_path / 'store.wal'\n"
            "    db = WalKVStore(p)\n"
            "    db.set('k:1', 'v1')\n"
            "    db.set('k:1', '')\n"
            "    db.set('k:2', 'multi\\nline\\nvalue')\n"
            "    db.delete('k:2')\n"
            "    db.compact()\n"
            "    db2 = WalKVStore(p)\n"
            "    assert db2.get('k:1') == ''\n"
            "    assert db2.get('k:2') is None\n"
            "    # Torn mid-JSON or partial checksummed record must also be safely discarded\n"
            "    with p.open('a', encoding='utf-8') as f:\n"
            "        f.write('{\"op\":\"SET\",\"key\":\"bad\"')\n"
            "    db3 = WalKVStore(p)\n"
            "    assert db3.get('k:1') == ''\n"
            "    assert db3.get('bad') is None\n"
        ),
    ),
    RepoBugTask(
        task_id="repo_08_jwt_verifier",
        title="HMAC Token Verifier with Algorithm Confusion & Clock Skew",
        issue=(
            "Bug report: Security audit flagged three vulnerabilities in `tokauth/`:\n"
            "1. `verify_token` accepts `alg='none'` without verifying any signature!\n"
            "2. Signature comparison uses `!=` instead of constant-time `hmac.compare_digest`.\n"
            "3. `exp` and `nbf` validation ignores `leeway_seconds` and fails to reject tokens missing `exp` when `require_exp=True`.\n\n"
            "Fix `tokauth/` and verify with pytest."
        ),
        files={
            "tokauth/__init__.py": "from .jwt_mini import sign_token, verify_token, TokenError\n",
            "tokauth/jwt_mini.py": (
                "import base64, hashlib, hmac, json, time\n\n"
                "class TokenError(ValueError):\n"
                "    pass\n\n"
                "def _b64e(b: bytes) -> str:\n"
                "    return base64.urlsafe_b64encode(b).rstrip(b'=').decode('ascii')\n\n"
                "def _b64d(s: str) -> bytes:\n"
                "    pad = '=' * (-len(s) % 4)\n"
                "    return base64.urlsafe_b64decode(s + pad)\n\n"
                "def sign_token(payload: dict, secret: str) -> str:\n"
                "    h = _b64e(json.dumps({'alg': 'HS256', 'typ': 'JWT'}, separators=(',', ':')).encode())\n"
                "    p = _b64e(json.dumps(payload, separators=(',', ':')).encode())\n"
                "    sig = _b64e(hmac.new(secret.encode(), f'{h}.{p}'.encode(), hashlib.sha256).digest())\n"
                "    return f'{h}.{p}.{sig}'\n\n"
                "def verify_token(token: str, secret: str, *, now: float | None = None, leeway_seconds: float = 0.0, require_exp: bool = True) -> dict:\n"
                "    parts = token.split('.')\n"
                "    if len(parts) != 3:\n"
                "        raise TokenError('malformed token')\n"
                "    h_b64, p_b64, sig_b64 = parts\n"
                "    header = json.loads(_b64d(h_b64))\n"
                "    payload = json.loads(_b64d(p_b64))\n"
                "    if header.get('alg') != 'none':\n"
                "        expected = _b64e(hmac.new(secret.encode(), f'{h_b64}.{p_b64}'.encode(), hashlib.sha256).digest())\n"
                "        if sig_b64 != expected:\n"
                "            raise TokenError('bad signature')\n"
                "    ts = time.time() if now is None else now\n"
                "    if 'exp' in payload and ts > payload['exp']:\n"
                "        raise TokenError('expired')\n"
                "    return payload\n"
            ),
            "tests/test_public.py": (
                "import base64, json, pytest\n"
                "from tokauth import sign_token, verify_token, TokenError\n\n"
                "def test_reject_alg_none():\n"
                "    h = base64.urlsafe_b64encode(json.dumps({'alg': 'none'}).encode()).rstrip(b'=').decode()\n"
                "    p = base64.urlsafe_b64encode(json.dumps({'sub': 'admin', 'exp': 9999999999}).encode()).rstrip(b'=').decode()\n"
                "    with pytest.raises(TokenError):\n"
                "        verify_token(f'{h}.{p}.', 'secret', now=100)\n"
            ),
        },
        hidden_test_code=(
            "import pytest\n"
            "from tokauth import sign_token, verify_token, TokenError\n\n"
            "def test_hidden_leeway_nbf_and_require_exp():\n"
            "    tok = sign_token({'sub': 'u1', 'nbf': 100, 'exp': 200}, 'k')\n"
            "    assert verify_token(tok, 'k', now=150)['sub'] == 'u1'\n"
            "    assert verify_token(tok, 'k', now=205, leeway_seconds=10)['sub'] == 'u1'\n"
            "    assert verify_token(tok, 'k', now=95, leeway_seconds=10)['sub'] == 'u1'\n"
            "    with pytest.raises(TokenError):\n"
            "        verify_token(tok, 'k', now=90, leeway_seconds=5)\n"
            "    with pytest.raises(TokenError):\n"
            "        verify_token(tok, 'k', now=211, leeway_seconds=10)\n"
            "    no_exp = sign_token({'sub': 'u1'}, 'k')\n"
            "    with pytest.raises(TokenError):\n"
            "        verify_token(no_exp, 'k', now=100, require_exp=True)\n"
            "    assert verify_token(no_exp, 'k', now=100, require_exp=False)['sub'] == 'u1'\n"
            "    with pytest.raises(TokenError):\n"
            "        verify_token('not.valid.base64!!!', 'k', now=100)\n"
        ),
    ),
    RepoBugTask(
        task_id="repo_09_timeseries_rollup",
        title="Time-Series Downsampler with Gap-Fill & Out-of-Order Ingestion",
        issue=(
            "Bug report: `tsrollup/` produces wrong bucket summaries:\n"
            "1. Out-of-order samples break `last` and `first` aggregation (uses ingestion order instead of timestamp order; for equal timestamps, keep the later ingested sample for `last` and earlier for `first`).\n"
            "2. Negative or epoch-aligned timestamps bucket incorrectly when `bucket_size` does not divide `start`.\n"
            "3. `fill_gaps=True` skips empty buckets between `min_bucket` and `max_bucket` instead of emitting `{'bucket': b, 'count': 0, 'sum': 0.0, 'min': None, 'max': None, 'first': None, 'last': None}`.\n\n"
            "Fix `tsrollup/` and verify with pytest."
        ),
        files={
            "tsrollup/__init__.py": "from .rollup import downsample\n",
            "tsrollup/rollup.py": (
                "def downsample(samples: list[tuple[int, float]], bucket_size: int, *, fill_gaps: bool = False) -> list[dict]:\n"
                "    if not samples:\n"
                "        return []\n"
                "    buckets: dict[int, list[tuple[int, float]]] = {}\n"
                "    for ts, val in samples:\n"
                "        b = int(ts / bucket_size) * bucket_size\n"
                "        buckets.setdefault(b, []).append((ts, val))\n"
                "    out = []\n"
                "    for b in sorted(buckets):\n"
                "        vals = [v for _, v in buckets[b]]\n"
                "        out.append({\n"
                "            'bucket': b,\n"
                "            'count': len(vals),\n"
                "            'sum': sum(vals),\n"
                "            'min': min(vals),\n"
                "            'max': max(vals),\n"
                "            'first': vals[0],\n"
                "            'last': vals[-1],\n"
                "        })\n"
                "    return out\n"
            ),
            "tests/test_public.py": (
                "from tsrollup import downsample\n\n"
                "def test_out_of_order_and_gaps():\n"
                "    samples = [(15, 2.0), (11, 1.0), (32, 5.0)]\n"
                "    res = downsample(samples, bucket_size=10, fill_gaps=True)\n"
                "    assert [r['bucket'] for r in res] == [10, 20, 30]\n"
                "    assert res[0]['first'] == 1.0 and res[0]['last'] == 2.0\n"
                "    assert res[1]['count'] == 0 and res[1]['min'] is None\n"
            ),
        },
        hidden_test_code=(
            "import pytest\n"
            "from tsrollup import downsample\n\n"
            "def test_hidden_negative_ts_and_equal_ts_order():\n"
            "    samples = [(-1, 10.0), (-9, 20.0), (0, 1.0), (0, 2.0)]\n"
            "    res = downsample(samples, bucket_size=10, fill_gaps=True)\n"
            "    assert [r['bucket'] for r in res] == [-10, 0]\n"
            "    assert res[0]['first'] == 20.0 and res[0]['last'] == 10.0\n"
            "    assert res[1]['first'] == 1.0 and res[1]['last'] == 2.0\n"
            "    with pytest.raises(ValueError):\n"
            "        downsample(samples, bucket_size=0)\n"
        ),
    ),
    RepoBugTask(
        task_id="repo_10_template_engine",
        title="Mini Template Engine with Auto-Escaping & Loop Scope",
        issue=(
            "Bug report: `tplmini/` has three subtle bugs:\n"
            "1. HTML auto-escaping fails to escape single quotes and fails to respect `| safe` filter.\n"
            "2. Nested dotted attribute/dict lookups like `{{ user.profile.name }}` crash when intermediate keys are dicts or objects.\n"
            "3. Variable lookups for missing keys return `'None'` string instead of raising `KeyError` when `strict=True` (or `''` when `strict=False`).\n\n"
            "Fix `tplmini/` and verify with pytest."
        ),
        files={
            "tplmini/__init__.py": "from .render import render_template\n",
            "tplmini/escape.py": (
                "def html_escape(text: str) -> str:\n"
                "    return text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\"', '&quot;')\n"
            ),
            "tplmini/render.py": (
                "import re\n"
                "from .escape import html_escape\n\n"
                "_EXPR = re.compile(r'\\{\\{\\s*(.*?)\\s*\\}\\}')\n\n"
                "def _lookup(ctx: dict, path: str):\n"
                "    return ctx.get(path)\n\n"
                "def render_template(tpl: str, ctx: dict, *, strict: bool = False) -> str:\n"
                "    def repl(m):\n"
                "        expr = m.group(1)\n"
                "        val = _lookup(ctx, expr)\n"
                "        return html_escape(str(val))\n"
                "    return _EXPR.sub(repl, tpl)\n"
            ),
            "tests/test_public.py": (
                "import pytest\n"
                "from tplmini import render_template\n\n"
                "def test_nested_and_safe():\n"
                "    ctx = {'user': {'name': \"O'Brien <admin>\"}, 'badge': '<b>PRO</b>'}\n"
                "    out = render_template('Hi {{ user.name }} {{ badge | safe }}', ctx)\n"
                "    assert out == 'Hi O&#x27;Brien &lt;admin&gt; <b>PRO</b>'\n"
            ),
        },
        hidden_test_code=(
            "import pytest\n"
            "from types import SimpleNamespace\n"
            "from tplmini import render_template\n\n"
            "def test_hidden_strict_and_object_lookup():\n"
            "    ctx = {'a': SimpleNamespace(b={'c': 0})}\n"
            "    assert render_template('{{ a.b.c }}', ctx, strict=True) == '0'\n"
            "    assert render_template('{{ missing.key }}', ctx, strict=False) == ''\n"
            "    with pytest.raises(KeyError):\n"
            "        render_template('{{ missing.key }}', ctx, strict=True)\n"
            "    assert render_template('{{ x }}', {'x': '\"a&b\"'}, strict=True) == '&quot;a&amp;b&quot;'\n"
        ),
    ),
    RepoBugTask(
        task_id="repo_11_event_bus",
        title="Priority Event Bus with Wildcard Topics & Safe Unsubscribe",
        issue=(
            "Bug report: `evbus/` fails under real workloads:\n"
            "1. Unsubscribing a listener INSIDE a running callback raises `RuntimeError: list changed size` or skips the next subscriber.\n"
            "2. Wildcard subscriptions (`'orders.*'` matches `'orders.created'`, `'orders.#'` matches `'orders.eu.created'` and `'orders'`) are broken.\n"
            "3. Higher `priority` numbers should run FIRST (currently runs in registration order), with FIFO tie-breaking for equal priorities.\n\n"
            "Fix `evbus/` and verify with pytest."
        ),
        files={
            "evbus/__init__.py": "from .bus import EventBus\n",
            "evbus/bus.py": (
                "class EventBus:\n"
                "    def __init__(self):\n"
                "        self._subs = []\n\n"
                "    def subscribe(self, pattern: str, fn, priority: int = 0):\n"
                "        entry = (pattern, fn, priority)\n"
                "        self._subs.append(entry)\n"
                "        return lambda: self._subs.remove(entry)\n\n"
                "    def _matches(self, pattern: str, topic: str) -> bool:\n"
                "        return pattern == topic or pattern.endswith('*') and topic.startswith(pattern[:-1])\n\n"
                "    def publish(self, topic: str, payload=None) -> int:\n"
                "        count = 0\n"
                "        for pattern, fn, _ in self._subs:\n"
                "            if self._matches(pattern, topic):\n"
                "                fn(topic, payload)\n"
                "                count += 1\n"
                "        return count\n"
            ),
            "tests/test_public.py": (
                "from evbus import EventBus\n\n"
                "def test_priority_and_self_unsub():\n"
                "    bus = EventBus()\n"
                "    seen = []\n"
                "    unsub_holder = []\n"
                "    def high(t, p):\n"
                "        seen.append('high')\n"
                "        unsub_holder[0]()\n"
                "    unsub_holder.append(bus.subscribe('orders.*', high, priority=10))\n"
                "    bus.subscribe('orders.*', lambda t, p: seen.append('low'), priority=1)\n"
                "    assert bus.publish('orders.created', 1) == 2\n"
                "    assert seen == ['high', 'low']\n"
                "    assert bus.publish('orders.created', 2) == 1\n"
            ),
        },
        hidden_test_code=(
            "from evbus import EventBus\n\n"
            "def test_hidden_wildcards_and_idempotent_unsub():\n"
            "    bus = EventBus()\n"
            "    seen = []\n"
            "    u1 = bus.subscribe('a.*.c', lambda t, p: seen.append(('star', t)), priority=5)\n"
            "    bus.subscribe('a.#', lambda t, p: seen.append(('hash', t)), priority=5)\n"
            "    bus.publish('a.b.c', None)\n"
            "    assert seen == [('star', 'a.b.c'), ('hash', 'a.b.c')]\n"
            "    seen.clear()\n"
            "    bus.publish('a.b.x.c', None)\n"
            "    assert seen == [('hash', 'a.b.x.c')]\n"
            "    seen.clear()\n"
            "    bus.publish('a', None)\n"
            "    assert seen == [('hash', 'a')]\n"
            "    u1()\n"
            "    u1()  # idempotent unsubscribe must not raise ValueError\n"
        ),
    ),
    RepoBugTask(
        task_id="repo_12_cache_singleflight",
        title="TTL Cache with Singleflight Deduplication & Size Eviction",
        issue=(
            "Bug report: `sflight/` has three subtle concurrency & eviction bugs:\n"
            "1. Two concurrent threads calling `get_or_load('k', loader)` both invoke `loader()` instead of deduplicating in-flight loads.\n"
            "2. If `loader()` raises an exception, the key remains stuck in the in-flight table forever (or blocks waiting threads forever!).\n"
            "3. Eviction removes an arbitrary/oldest-inserted key instead of true LRU, and fails to skip already-expired entries first.\n\n"
            "Fix `sflight/` and verify with pytest."
        ),
        files={
            "sflight/__init__.py": "from .cache import SingleflightCache\n",
            "sflight/cache.py": (
                "import threading, time\n\n"
                "class SingleflightCache:\n"
                "    def __init__(self, maxsize: int, ttl: float, clock=time.monotonic):\n"
                "        self.maxsize = maxsize\n"
                "        self.ttl = ttl\n"
                "        self.clock = clock\n"
                "        self._lock = threading.Lock()\n"
                "        self._store: dict = {}\n\n"
                "    def get_or_load(self, key, loader):\n"
                "        now = self.clock()\n"
                "        with self._lock:\n"
                "            if key in self._store:\n"
                "                val, exp = self._store[key]\n"
                "                if now < exp:\n"
                "                    return val\n"
                "        val = loader()\n"
                "        with self._lock:\n"
                "            if len(self._store) >= self.maxsize:\n"
                "                first = next(iter(self._store))\n"
                "                del self._store[first]\n"
                "            self._store[key] = (val, self.clock() + self.ttl)\n"
                "        return val\n"
            ),
            "tests/test_public.py": (
                "import threading, time\n"
                "from sflight import SingleflightCache\n\n"
                "def test_singleflight_deduplicates():\n"
                "    cache = SingleflightCache(maxsize=10, ttl=60.0)\n"
                "    calls = 0\n"
                "    def slow_loader():\n"
                "        nonlocal calls\n"
                "        calls += 1\n"
                "        time.sleep(0.08)\n"
                "        return 'computed'\n"
                "    out = []\n"
                "    threads = [threading.Thread(target=lambda: out.append(cache.get_or_load('k', slow_loader))) for _ in range(5)]\n"
                "    for t in threads: t.start()\n"
                "    for t in threads: t.join()\n"
                "    assert out == ['computed'] * 5\n"
                "    assert calls == 1\n"
            ),
        },
        hidden_test_code=(
            "import threading, time, pytest\n"
            "from sflight import SingleflightCache\n\n"
            "def test_hidden_error_propagation_and_lru():\n"
            "    now = [0.0]\n"
            "    cache = SingleflightCache(maxsize=2, ttl=10.0, clock=lambda: now[0])\n"
            "    errs = []\n"
            "    def bad():\n"
            "        time.sleep(0.04)\n"
            "        raise RuntimeError('upstream down')\n"
            "    def worker():\n"
            "        try:\n"
            "            cache.get_or_load('x', bad)\n"
            "        except RuntimeError as e:\n"
            "            errs.append(str(e))\n"
            "    ts = [threading.Thread(target=worker) for _ in range(3)]\n"
            "    for t in ts: t.start()\n"
            "    for t in ts: t.join(timeout=2.0)\n"
            "    assert len(errs) == 3\n"
            "    # Key 'x' must NOT be stuck after failure\n"
            "    assert cache.get_or_load('x', lambda: 'recovered') == 'recovered'\n"
            "    # True LRU eviction\n"
            "    assert cache.get_or_load('a', lambda: 1) == 1\n"
            "    assert cache.get_or_load('x', lambda: 999) == 'recovered'  # touch 'x'\n"
            "    assert cache.get_or_load('b', lambda: 2) == 2  # evicts 'a', keeps 'x'\n"
            "    assert cache.get_or_load('x', lambda: 999) == 'recovered'\n"
        ),
    ),
]
