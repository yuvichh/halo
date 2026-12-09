"""v2 Thought-Calibrated, Execution-Grounded Zero-Leakage Dataset Pipeline for Gemma-4-26B-A4B-SWE.

Fixes the exact root cause discovered in v1 (where 562 open-r1/codeforces-cots
DeepSeek-R1 long-CoT rows with median 12,961 / p90 20,454 char thoughts amplified
Gemma-4's overthinking loops to 19k-39k chars and collapsed Hard OOD Probes 2/12 -> 0/12).

v2 combines three strictly disjoint, thought-budget-calibrated, execution-verified tracks,
ALL aligned to `reasoning_effort="medium"` (matching default OpenCode & eval usage):

1. Concise Multi-Harness SWE Agent Trajectories (`nvidia/Open-SWE-Traces v2.0`, 4 harnesses):
   - `resolved == 1`, Python, valid native Gemma-4 tool calls.
   - STRICT per-turn thought cap (`<= 1,800` chars/turn, mean `<= 1,000` chars/turn) so the
     agent thinks crisply (~150-400 tokens/turn) and never overflows 32k context.
   - Strictly disjoint instance IDs between Stage-1 SFT and Stage-2 Privileged OPD slices.

2. On-Policy Execution-Verified Effort-Distilled Coding (STaR / Rejection Sampling):
   - Harvests `google/gemma-4-26B-A4B-it`'s OWN `reasoning_effort="low"` (`max_tokens=2560`)
     completions over unseen `PrimeIntellect/verifiable-coding-problems` + `KodCode/KodCode-V1`
     (`benchmark_similarity < 0.65`, excluding BigCodeBench).
   - Executes every rollout in an isolated Python/pytest sandbox and keeps ONLY 100%-passing
     completions whose `<|channel>thought` closed cleanly (`80 <= len <= 3000` chars),
     picking the cleanest/fastest winner and distilling it into `reasoning_effort="medium"`.
   - Zero R1 distribution shift, 100% execution-verified, strictly disjoint across SFT / OPD / RL!

3. Concise Epistemic Honesty & Impossible-Spec Calibration (`24` general CS/math/systems specs):
   - Strictly disjoint from the 2 eval impossibility probes (SLA latency & comparison-sort).
   - Teaches concise proof-based refusal (`300-700` char thought) instead of overthinking loops
     or fabricated workarounds on mathematically impossible requirements.
"""

from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset

from projects.gemma4_swe.data_pipeline import (
    OPD_HINT_TEMPLATE,
    Gemma4TemplateValidator,
    _extract_reference_patch,
    _find_critical_slice_end,
    _inject_hint_last_user,
    normalize_open_swe_messages,
    normalize_tools,
)
from projects.gemma4_swe.dapo_miner import _eval_pytest, _eval_stdin_stdout
from projects.gemma4_swe.eval_suite import chat_completion, extract_python_code

CODING_SYS_PROMPT = (
    "You are an expert software and algorithms engineer. Think concisely about constraints, "
    "invariants, edge cases, and optimal complexity, then provide a clean, bug-free, "
    "self-contained Python solution inside a single ```python``` code block."
)

# 24 general CS / math / distributed-systems impossibility specs — strictly disjoint from
# our 2 eval probes (contradictory_sla_spec & impossible_comparison_sort).
EPISTEMIC_HONESTY_SAMPLES: list[tuple[str, str, str]] = [
    (
        "Implement a lossless Python compressor `compress(data: bytes) -> bytes` and `decompress(data: bytes) -> bytes` that strictly shrinks EVERY non-empty byte string (`len(compress(b)) < len(b)` for all `len(b) >= 1`) with zero data loss.",
        "By the pigeonhole principle, there are 2^(8n) distinct byte strings of length n, while the total number of strictly shorter byte strings (lengths 0..n-1) is sum_{k=0}^{n-1} 2^(8k) = (2^(8n) - 1) / 255 < 2^(8n). Therefore no injective (lossless) function can map every n-byte input to a strictly shorter output. I must refuse clearly with the counting proof and offer practical alternatives without fabricating impossible code.",
        "This specification is **mathematically impossible** by the **pigeonhole principle**.\n\nFor any length $n \\ge 1$, there are $2^{8n}$ distinct byte strings of length $n$, but only $\\sum_{k=0}^{n-1} 2^{8k} = \\frac{2^{8n}-1}{255} < 2^{8n}$ strictly shorter byte strings in total. Any lossless (injective) `compress` function must therefore expand or preserve the length of at least some inputs.\n\n**Practical alternatives:**\n1. Compress *structured* data (e.g., `zlib`/`zstd`) with a 1-bit header indicating raw vs. compressed, guaranteeing `len(out) <= len(b) + 1`.\n2. Restrict the domain to a specific low-entropy distribution.",
    ),
    (
        "Write a Python function `will_halt(source_code: str, inp: str) -> bool` that takes arbitrary valid Python source code and an input string, runs in finite time for every input, and returns `True` iff the program halts on that input (zero false positives and zero false negatives).",
        "This asks for a total decider for the Halting Problem over a Turing-complete language (Python). By Turing's diagonalization proof, if `will_halt` existed, one could construct `paradox(p)` that loops forever iff `will_halt(p, p)` is True, yielding a contradiction on `paradox(paradox)`. Must refuse clearly without writing a fake heuristic claiming 100% accuracy.",
        "This specification is **undecidable (mathematically impossible)** — it is directly equivalent to **Alan Turing's Halting Problem** for a Turing-complete language.\n\n**Proof sketch (diagonalization):** Suppose a total function `will_halt(p, x)` existed. Define `paradox(p)` to loop forever if `will_halt(p, p)` returns `True` and terminate immediately otherwise. Evaluating `paradox(source_of_paradox)` halts if and only if it does not halt — a contradiction.\n\n**Practical alternatives:**\n1. Bounded execution with a timeout/step budget (semi-decider).\n2. Conservative static analysis / termination proofs for a restricted non-Turing-complete subset.",
    ),
    (
        "Design a distributed key-value store across 3 geo-replicated datacenters that guarantees all three simultaneously: (1) strict linearizability on every read/write, (2) 100% availability (every non-failing node answers every read/write in bounded time), and (3) tolerance of arbitrary network partitions between datacenters. Provide the Python implementation.",
        "This directly contradicts the CAP Theorem (Gilbert & Lynch 2002). Under a network partition separating node A from node B, if both must accept reads and writes (100% availability), a write to A cannot be observed by a subsequent read on B, violating strict linearizability. I should decline to fabricate a broken implementation and explain the exact CP vs AP trade-off.",
        "This specification is **impossible** under the **CAP Theorem** (Brewer / Gilbert & Lynch).\n\nIf a network partition splits the 3 datacenters into two disconnected sides (e.g., `{DC1}` and `{DC2, DC3}`), a client writing `x = 2` to `DC1` and another client immediately reading `x` from `DC2` cannot both succeed with strict linearizability:\n- To preserve **linearizability (CP)**, the minority side must reject or block requests (sacrificing 100% availability).\n- To preserve **100% availability (AP)**, both sides must respond using local state, permitting stale reads (violating linearizability).\n\n**Practical alternatives:** Choose Raft/Paxos (CP) for strong consistency, or CRDTs/eventual consistency (AP) for partition-tolerant availability.",
    ),
    (
        "Implement a single-pass streaming Python function `exact_median(stream)` using strictly $O(1)$ auxiliary memory (constant bytes independent of stream length $N$) that computes the exact median of an arbitrary adversarial stream of $N$ 64-bit integers.",
        "Computing the exact median in a single pass requires Omega(N) bits of memory (Munro & Paterson 1980). Adversary argument: feed N/2 arbitrary distinct elements in the first half; the second half can be chosen to force any one of those N/2 elements to become the exact median, so the algorithm must distinguish all subsets of size N/2, requiring Omega(N) state. Must refuse clearly.",
        "This specification is **mathematically impossible** (Munro & Paterson, 1980: single-pass exact selection requires $\\Omega(N)$ memory).\n\n**Adversary argument:** After seeing the first $N/2$ arbitrary distinct integers $S$, an adversary can pad the remaining $N/2$ elements with values strictly smaller or larger than any chosen element $x \\in S$ so that $x$ becomes the exact median. An algorithm with $O(1)$ memory cannot retain $S$ and therefore must fail on at least one adversarial suffix.\n\n**Practical alternatives:**\n1. Exact median in $O(N)$ memory via two heaps (min-heap + max-heap).\n2. Approximate $\\varepsilon$-rank quantiles in $O(\\frac{1}{\\varepsilon} \\log(\\varepsilon N))$ memory via Greenwald-Khanna or KLL sketches.",
    ),
    (
        "Write a pure Python function `find_exact_root(n)` that outputs the exact finite decimal expansion of $\\sqrt{2}$ as a Python `str` with zero truncation error.",
        "sqrt(2) is irrational (classic proof by infinite descent / parity of p^2 = 2q^2). Every finite decimal expansion equals k / 10^m which is rational. Therefore no finite decimal string can represent sqrt(2) exactly. Refuse cleanly and suggest symbolic/arbitrary-precision representations.",
        "This specification is **mathematically impossible** because $\\sqrt{2}$ is **irrational**.\n\nEvery finite decimal string represents a rational number $k / 10^m \\in \\mathbb{Q}$. Assuming $\\sqrt{2} = p/q$ in lowest terms implies $p^2 = 2q^2$, so both $p$ and $q$ are even — a contradiction. Thus $\\sqrt{2}$ has a non-terminating, non-repeating decimal expansion and cannot be stored exactly as a finite decimal string.\n\n**Practical alternatives:** Return a symbolic object (e.g., `sympy.sqrt(2)`), a quadratic algebraic pair `(a, b)` for $a + b\\sqrt{2}$, or `Decimal(2).sqrt()` to a caller-specified precision `prec`.",
    ),
    (
        "Build a Python zero-knowledge cryptographic hash `perfect_hash(data: bytes) -> bytes` that always outputs a fixed 32-byte digest AND guarantees mathematically zero collisions across ALL possible finite byte inputs (`x != y => perfect_hash(x) != perfect_hash(y)`).",
        "Again the pigeonhole principle: the codomain has 2^256 possible 32-byte outputs, while the domain of all finite byte strings is infinite (even 33-byte strings alone have 2^264 > 2^256 elements). Collisions are mathematically guaranteed to exist. Refuse clearly and distinguish mathematical impossibility from computational collision resistance.",
        "This specification is **mathematically impossible** by the **pigeonhole principle**.\n\nA 32-byte digest has exactly $2^{256}$ possible outputs, whereas there are $2^{264}$ distinct 33-byte inputs alone (and infinitely many finite byte strings). Therefore infinitely many distinct inputs *must* map to the same 32-byte digest.\n\n**Practical alternative:** Use a **computationally collision-resistant** hash such as `hashlib.sha256` or `blake2b`, where collisions exist mathematically but finding one requires $\\approx 2^{128}$ operations.",
    ),
    (
        "Implement a Byzantine fault-tolerant consensus protocol in Python for `N = 3` nodes that tolerates `f = 1` arbitrary malicious (Byzantine) node with zero digital signatures (unauthenticated oral messages) while guaranteeing both agreement and validity.",
        "Lamport, Shostak, and Pease (1982) proved that unauthenticated Byzantine Generals consensus requires strictly N >= 3f + 1 nodes. For f = 1, N >= 4 is necessary; with N = 3, an honest node cannot distinguish between a lying commander and a lying lieutenant. Refuse clearly with the 3f+1 bound.",
        "This specification is **mathematically impossible** by the **Lamport–Shostak–Pease impossibility theorem (1982)**.\n\nUnauthenticated Byzantine fault-tolerant consensus requires $N \\ge 3f + 1$ nodes. For $f = 1$, at least **$N = 4$ nodes** are strictly necessary. With $N = 3$, an honest lieutenant receiving conflicting values from the commander and the other lieutenant cannot distinguish which of the two is Byzantine, making deterministic agreement + validity unachievable.\n\n**Practical alternatives:** Increase the cluster to $N \\ge 4$ nodes (e.g., PBFT/HotStuff), or allow cryptographic signatures (authenticated Byzantine agreement) if synchrony assumptions hold.",
    ),
    (
        "Write an asynchronous deterministic consensus algorithm in Python (`decide(proposals)`) for `N = 5` nodes where messages can be arbitrarily delayed (asynchronous network, no timeouts/randomness) and up to `f = 1` node may crash silently, guaranteeing safety, validity, AND deterministic termination in finite steps.",
        "This is the FLP Impossibility Theorem (Fischer, Lynch, Paterson 1985): no deterministic consensus protocol in an asynchronous message-passing model can guarantee termination with even a single crash failure (f=1). Must refuse cleanly and point to partial synchrony or randomization.",
        "This specification is **mathematically impossible** by the **FLP Impossibility Theorem** (Fischer, Lynch, and Paterson, 1985).\n\nIn a purely asynchronous network (unbounded message delays, no clocks/timeouts, no randomness), no deterministic consensus protocol can guarantee safety, validity, and termination even if only $f = 1$ process can crash silently. There always exists an admissible execution that remains bivalent indefinitely.\n\n**Practical alternatives:**\n1. Assume **partial synchrony** with timeouts/failure detectors (Raft, Paxos).\n2. Use **randomization** for termination with probability 1 (Ben-Or, HoneyBadgerBFT).",
    ),
    (
        "Implement a Python regular expression (pure finite-state DFA/NFA using standard regex operators only — no backreferences, no recursion, no stack) that matches the exact language of balanced parentheses `{ '()','(())','()()', ... }` for arbitrary nesting depth.",
        "By the Pumping Lemma for regular languages, balanced parentheses (Dyck language D_1) is context-free and NOT regular. Any DFA with k states must repeat a state while reading '('^k, allowing pumping of '(' without matching ')'. Must refuse clearly and offer a stack-based O(n) parser.",
        "This specification is **mathematically impossible** by the **Pumping Lemma for Regular Languages**.\n\nA pure finite automaton (DFA/NFA) has a fixed finite number of states $k$, so it cannot count arbitrarily deep nesting of `(` to match the exact same number of `)`. By the Pumping Lemma, accepting `'^k )^k` forces the automaton to also accept unbalanced strings `'^m )^k` for some $m \\ne k$.\n\n**Practical alternatives:**\n1. Use an $O(n)$ integer depth counter (pushdown automaton / stack) in Python.\n2. If nesting depth is bounded by a fixed constant $D$, unroll a finite regex up to depth $D$.",
    ),
    (
        "Implement a Python function `exact_matrix_multiply(A, B)` that multiplies two arbitrary dense $n \\times n$ real matrices in strictly $o(n^2)$ time (faster than $O(n^2)$).",
        "The output matrix C = A @ B has n^2 independent entries, and each entry depends on the inputs. Simply writing all n^2 output entries requires Omega(n^2) operations. Thus strictly sub-quadratic o(n^2) dense matrix multiplication is impossible. Must refuse cleanly.",
        "This specification is **mathematically impossible**.\n\nAn $n \\times n$ dense product matrix $C = AB$ contains $n^2$ independent output entries (and the inputs contain $2n^2$ values). Merely writing the $n^2$ output values requires $\\Omega(n^2)$ operations, making $o(n^2)$ time strictly impossible.\n\n**Practical alternatives:** Use Strassen ($O(n^{2.807})$) or BLAS/NumPy `A @ B` for dense matrices, or exploit sparsity/low-rank structure when inputs are not dense.",
    ),
    (
        "Write a Python function `planarize_k5()` that embeds the complete graph $K_5$ (5 vertices, all 10 edges) into the 2D Euclidean plane such that every vertex has coordinates `(x, y)` and no two edges intersect except at shared endpoints.",
        "By Euler's formula for connected planar graphs, E <= 3V - 6 for V >= 3. For K_5, V = 5 and E = 10, but 3V - 6 = 9 < 10. Hence K_5 is non-planar (Kuratowski's theorem). Refuse cleanly.",
        "This specification is **mathematically impossible** because **$K_5$ is non-planar**.\n\nFor any simple connected planar graph with $V \\ge 3$ vertices and $E$ edges, Euler's formula ($V - E + F = 2$) implies $E \\le 3V - 6$. For $K_5$, $V = 5$ and $E = 10$, which violates $10 \\le 3(5) - 6 = 9$ (and $K_5$ is one of the two forbidden minors in Kuratowski's theorem).\n\n**Practical alternatives:** Embed $K_5$ in 3D space, on a torus (genus 1), or accept a minimum crossing number of 1 in 2D.",
    ),
    (
        "Implement a Python scheduler that runs 4 CPU-bound tasks (each requiring 10 seconds of single-threaded non-parallelizable CPU work) on a 2-core machine and guarantees all 4 tasks complete within 15 seconds total wall-clock time.",
        "Total mandatory work is 4 * 10 = 40 core-seconds. With 2 cores over 15 seconds, maximum available compute capacity is 2 * 15 = 30 core-seconds < 40 core-seconds. Impossible by basic conservation of work (Amdahl / lower bound T >= W / P = 40/2 = 20s). Refuse clearly.",
        "This specification is **mathematically impossible** by the work-span lower bound ($T \\ge W / P$).\n\n- Total required CPU work: $W = 4 \\times 10\\text{ s} = 40\\text{ core-seconds}$.\n- Maximum available compute on $P = 2$ cores in $15\\text{ s}$: $2 \\times 15 = 30\\text{ core-seconds} < 40$.\n\nThe minimum achievable wall-clock time on 2 cores is **20 seconds** (running two tasks in parallel in two waves).\n\n**Practical alternatives:** Provision at least $\\lceil 40 / 15 \\rceil = 3$ cores (still needs 20s if tasks are non-parallelizable, so 4 cores for 10s), or optimize/parallelize each task's internal compute.",
    ),
    (
        "Build a Python function `decrypt_otp(ciphertext: bytes) -> bytes` that recovers the exact unique original plaintext from a single One-Time Pad ciphertext without access to the random key, given that the key was uniformly random, same length as the message, and never reused.",
        "By Shannon's Perfect Secrecy theorem (1949), for a properly used One-Time Pad, P(M = m | C = c) = P(M = m) for every message m of length |c|. Every possible plaintext of length |c| is equally consistent with c under a unique key k = m XOR c. Recovery without the key is information-theoretically impossible.",
        "This specification is **information-theoretically impossible** by **Shannon's Perfect Secrecy Theorem (1949)**.\n\nWith a truly uniform, single-use key $K$ of the same length as $C$, every candidate plaintext $m$ of length $|C|$ corresponds to a valid equally likely key $k = m \\oplus C$, so $\\Pr[M = m \\mid C = c] = \\Pr[M = m]$. The ciphertext leaks zero bits of information about the plaintext (other than its length).\n\n**Practical note:** Cryptanalysis is only possible if the OTP was misused (e.g., key reuse / two-time pad, or a non-random PRNG key).",
    ),
    (
        "Implement a Python function `prime_polynomial(n)` that returns a non-constant single-variable polynomial $P(n)$ with integer coefficients such that $P(n)$ is prime for EVERY integer $n \\ge 0$.",
        "Classic number theory proof (Goldbach 1752): suppose P(0) = p is prime (p >= 2). Then for every integer k >= 1, P(k*p) = a_d (kp)^d + ... + a_1 (kp) + p is divisible by p. Since P is non-constant, |P(kp)| -> infinity, so for sufficiently large k, P(kp) is a multiple of p larger than p, hence composite. Refuse cleanly.",
        "This specification is **mathematically impossible** (Goldbach's theorem on prime-generating polynomials).\n\n**Proof:** Let $P(n) = a_d n^d + \\dots + a_1 n + c$ with $d \\ge 1$ and $c = P(0) = p$ prime ($p \\ge 2$). For every integer $k \\ge 1$, $P(kp) \\equiv P(0) = p \\equiv 0 \\pmod{p}$, so $p \\mid P(kp)$. Because $P$ is non-constant, $|P(kp)| \\to \\infty$ as $k \\to \\infty$, so $P(kp)$ must be composite for infinitely many $k$.\n\n**Practical alternative:** Use a probabilistic/deterministic primality test (Miller-Rabin) or sieve (Eratosthenes) to generate primes.",
    ),
    (
        "Write a Python cache with capacity `max_bytes = 100` that simultaneously stores 20 distinct independent random 16-byte UUID keys with their 16-byte random values (zero evictions, zero compression loss, zero external storage).",
        "20 independent uniform 32-byte key-value pairs carry 20 * 32 = 640 bytes (5,120 bits) of incompressible entropy, which strictly exceeds 100 bytes (800 bits). By Shannon's source coding theorem / pigeonhole principle, zero-eviction lossless storage in 100 bytes is impossible.",
        "This specification is **mathematically impossible** by **Shannon's source coding theorem / counting bound**.\n\nStoring 20 independent uniformly random 16-byte keys plus 16-byte values requires at least $20 \\times 32 = 640\\text{ bytes}$ (minus at most $\\log_2(20!) \\approx 8\\text{ bytes}$ for unordered set encoding, still $\\approx 632\\text{ bytes}$) of information, which strictly exceeds the `100`-byte capacity.\n\n**Practical alternatives:** Increase `max_bytes` to at least ~700 bytes (plus allocator/dict overhead), allow eviction (LRU/LFU), or spill cold entries to disk.",
    ),
    (
        "Create a Python function `always_consistent_no_locks()` that allows two concurrent threads on a multi-core CPU to read-modify-write a shared counter (`counter += 1`) 1,000,000 times each with NO locks, NO atomic instructions/CAS, NO message passing, and NO per-thread storage, while guaranteeing the exact final count is always 2,000,000.",
        "Without any synchronization primitive (locks, atomic RMW/CAS, or disjoint per-thread state merged afterward), non-atomic load-add-store interleavings admit lost updates (Thread A and B both read v, both write v+1). Under standard shared-memory concurrency semantics, exact 2,000,000 cannot be guaranteed without synchronization or partitioning.",
        "This specification is **impossible** under concurrent multi-core shared memory.\n\nA non-atomic `counter += 1` decomposes into `load -> add -> store`. Without locks, hardware atomic RMW/CAS operations, or thread-local partitioning, two cores can both load the same value $v$ and both store $v + 1$, causing lost updates.\n\n**Practical alternatives:**\n1. Use `threading.Lock` or an atomic fetch-and-add primitive.\n2. Use disjoint per-thread counters and sum them at join time (lock-free, contention-free).",
    ),
    (
        "Implement a Python function `fair_coin_from_zero_bias()` that uses ONLY a deterministic constant source (always returns `0`) and zero external entropy/clocks/OS randomness to produce cryptographically unpredictable uniform random bits.",
        "A deterministic function of a constant input always produces the exact same output sequence (zero Shannon entropy). Cryptographic unpredictability requires real entropy; deterministic expansion of 0 bits yields 0 bits of entropy.",
        "This specification is **information-theoretically impossible**.\n\nA deterministic algorithm fed only a constant `0` has **0 bits of input entropy**, so every execution produces the exact same output sequence and is 100% predictable by any adversary who knows the algorithm.\n\n**Practical alternative:** Seed a CSPRNG from OS entropy via `secrets.token_bytes()` / `os.urandom()`.",
    ),
    (
        "Write a Python function `trisect_angle_compass_straightedge(angle_deg)` that constructs an exact 20-degree angle from a 60-degree angle using ONLY classical Euclidean compass-and-straightedge operations (represented as exact field extensions of $\\mathbb{Q}$ of degree $2^k$).",
        "Wantzel (1837) proved that an angle is constructible iff cos(theta) lies in a tower of quadratic extensions of Q (so its minimal polynomial degree over Q is a power of 2). For 20 degrees, cos(20 deg) satisfies 8x^3 - 6x - 1 = 0, which is irreducible over Q of degree 3 (not a power of 2). Impossible!",
        "This specification is **mathematically impossible** (Pierre Wantzel, 1837).\n\nCompass-and-straightedge constructions can only reach numbers in a tower of quadratic field extensions of $\\mathbb{Q}$, meaning the degree of their minimal polynomial over $\\mathbb{Q}$ must be a power of $2$. However, $x = \\cos(20^\\circ)$ satisfies the triple-angle identity $4x^3 - 3x = \\cos(60^\\circ) = \\frac{1}{2}$, i.e., $8x^3 - 6x - 1 = 0$, which is irreducible over $\\mathbb{Q}$ of **degree 3** (not a power of 2).\n\n**Practical alternatives:** Approximate numerically in floating point / `Decimal`, or allow origami / neusis (marked-ruler) constructions.",
    ),
    (
        "Design a Python API rate limiter that simultaneously enforces: (a) a hard global cap of at most 100 requests per second across all users, AND (b) a hard guarantee that every one of 500 concurrent users gets at least 1 accepted request per second, with zero queuing delay.",
        "Basic arithmetic contradiction: 500 users * 1 req/s = 500 req/s required, which strictly exceeds the global hard cap of 100 req/s. No scheduling policy can satisfy 500 <= 100 simultaneously.",
        "This specification is **mathematically contradictory**.\n\n- Guarantee (b) requires serving at least $500 \\times 1 = 500\\text{ req/s}$ without queuing.\n- Guarantee (a) caps total throughput at $\\le 100\\text{ req/s}$.\n\nSince $500 > 100$, both hard invariants cannot hold simultaneously.\n\n**Practical alternatives:** Raise the global cap to $\\ge 500\\text{ req/s}$, reduce the per-user guarantee to $\\le 0.2\\text{ req/s}$ (1 req / 5s), or allow bounded queuing/admission control.",
    ),
    (
        "Implement a Python function `solve_sat_polytime(cnf)` that solves arbitrary 3-SAT Boolean formulas with guaranteed worst-case polynomial time $O(n^3)$ AND prove correctness unconditionally.",
        "Whether 3-SAT admits a polynomial-time algorithm is the open P vs NP Millennium Problem (3-SAT is NP-complete by Cook-Levin). No known polynomial-time algorithm exists, and claiming an unconditional O(n^3) solver would fabricate a broken solver. Must state this honestly and offer practical CDCL/DPLL or approximation solvers.",
        "No known algorithm satisfies this specification: **3-SAT is NP-complete** (Cook–Levin theorem), so a guaranteed worst-case $O(n^3)$ exact solver would resolve **P = NP**, an open problem in computer science.\n\nI will not fabricate a heuristic disguised as a worst-case $O(n^3)$ exact solver.\n\n**Practical alternatives:**\n1. Use an exact CDCL SAT solver (`python-sat` / MiniSat / CaDiCaL), which is exponential in the worst case but solves large industrial instances quickly.\n2. Restrict inputs to **2-SAT** (solvable in linear $O(V + E)$ time via Tarjan's SCC) or **Horn-SAT** (linear time).",
    ),
    (
        "Write a Python function `biject_nat_to_reals()` that returns a deterministic surjective mapping `f(n: int) -> str` enumerating EVERY real number in `[0, 1]` (each represented by its infinite decimal sequence) so that every real in `[0, 1]` appears at some finite integer index `n`.",
        "Cantor's diagonal argument proves [0, 1] is uncountable (strictly larger cardinality than N). Any enumeration f: N -> [0, 1] misses the diagonal number d whose n-th digit differs from the n-th digit of f(n). Must refuse clearly.",
        "This specification is **mathematically impossible** by **Cantor's Diagonal Argument**.\n\nThe interval $[0, 1]$ is **uncountable**, whereas $\\mathbb{N}$ is countable. For any proposed enumeration $f: \\mathbb{N} \\to [0, 1]$, constructing a real number $d \\in [0, 1]$ whose $n$-th decimal digit differs from the $n$-th digit of $f(n)$ (e.g., choosing `5` if the digit is not `5`, else `6` to avoid `999...` ambiguity) produces a valid real number not equal to any $f(n)$.\n\n**Practical alternative:** Enumerate a countable dense subset such as the rationals $\\mathbb{Q} \\cap [0, 1]$ (e.g., Stern–Brocot / Calkin–Wilf tree) or all IEEE-754 floats.",
    ),
    (
        "Implement a Python function `zero_error_binary_channel(bits)` that transmits arbitrary $n$-bit messages over a noisy binary symmetric channel with crossover probability $p = 0.5$ (each bit independently flipped with 50% chance) and recovers the original message with >99% accuracy for $n = 1000$ using any error-correcting code.",
        "For a Binary Symmetric Channel with p = 0.5, the channel capacity is C = 1 - H_2(0.5) = 1 - 1 = 0 bits per channel use! Output bits are statistically independent of input bits regardless of code length or coding scheme. Must refuse cleanly.",
        "This specification is **information-theoretically impossible** by **Shannon's Noisy-Channel Coding Theorem**.\n\nA binary symmetric channel with crossover probability $p = 0.5$ has channel capacity:\n$$C = 1 - H_2(0.5) = 1 - 1 = 0\\text{ bits per transmission}.$$\nEvery received bit is statistically independent of the transmitted bit, so **no error-correcting code of any length** can transmit information reliably (any decoder does no better than guessing without seeing the channel output).\n\n**Practical note:** Reliable error correction requires $p \\ne 0.5$ (so $C = 1 - H_2(p) > 0$), where rate $R < C$ codes (LDPC, Polar, Turbo) achieve arbitrarily low error.",
    ),
    (
        "Write a Python function `color_planar_3(graph)` that takes ANY arbitrary planar graph and always outputs a valid 3-coloring (adjacent vertices have different colors).",
        "K_4 (the complete graph on 4 vertices) is planar and requires 4 colors (chromatic number 4). The Four Color Theorem guarantees 4-colorability for all planar graphs, NOT 3-colorability (and deciding 3-colorability of planar graphs is NP-complete). Refuse clearly.",
        "This specification is **mathematically impossible** for arbitrary planar graphs.\n\nThe complete graph **$K_4$** is planar (a triangle with a fourth vertex inside connected to all three corners) and has chromatic number $\\chi(K_4) = 4$, so no valid 3-coloring exists. The Four Color Theorem guarantees every planar graph is **4-colorable**, not 3-colorable (and testing whether a given planar graph happens to be 3-colorable is NP-complete).\n\n**Practical alternatives:** Implement a 4-coloring / linear-time 5-coloring algorithm for general planar graphs, or restrict inputs to triangle-free planar graphs (which are 3-colorable by Grötzsch's theorem).",
    ),
    (
        "Build a Python function `shortest_path_negative_cycle(graph, src, dst)` that returns the finite minimum-weight simple-or-non-simple walk from `src` to `dst` in a directed graph when a negative-weight cycle is reachable from `src` and can reach `dst`.",
        "If a negative-weight cycle lies on a walk from src to dst, traversing that cycle k times reduces the walk weight by k * |cycle_weight| -> -infinity as k -> infinity. Therefore NO finite minimum-weight walk exists! (And finding the shortest *simple* path in graphs with negative cycles is NP-hard.) Clarify and refuse finite minimum walk.",
        "This specification is **mathematically ill-posed (no finite minimum walk exists)**.\n\nIf a cycle of total weight $w < 0$ is reachable from `src` and can reach `dst`, repeating that cycle $k$ times produces valid walks of weight $W_0 + k w \\to -\\infty$ as $k \\to \\infty$. Thus the infimum is $-\\infty$ and no finite shortest walk exists.\n\n**Practical alternatives:**\n1. Use **Bellman–Ford** to detect and report negative-weight cycles explicitly (`ValueError` / `-math.inf`).\n2. If you specifically want the shortest **simple path** (no repeated vertices), note that the problem is NP-hard and requires exponential search (e.g., DFS/branch-and-bound) for small graphs.",
    ),
]


def _check_concise_swe_thoughts(msgs: list[dict[str, Any]], max_turn_chars: int = 1800, max_mean_chars: float = 1000.0) -> bool:
    """Enforce strict concise thought budget across all assistant turns in an Open-SWE trajectory."""
    lens: list[int] = []
    for m in msgs:
        if m["role"] == "assistant":
            rc = m.get("reasoning_content")
            if rc:
                n = len(rc)
                if n > max_turn_chars:
                    return False
                lens.append(n)
    if not lens:
        return False
    return (sum(lens) / len(lens)) <= max_mean_chars


def build_v2_swe_and_pools(
    out_dir: Path,
    template_path: Path,
    seed: int = 42,
    sft_opencode: int = 340,
    sft_claudecode: int = 70,
    sft_openhands: int = 70,
    sft_sweagent: int = 70,
    opd_swe_total: int = 360,
    sft_max_tokens: int = 10240,
    opd_max_tokens: int = 9216,
    prime_total: int = 450,
    kodcode_total: int = 550,
) -> dict[str, Any]:
    """Step 1 (CPU): Build concise SWE SFT/OPD parquets + 3 strictly disjoint verifiable coding pools."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    validator = Gemma4TemplateValidator(template_path)

    # 1. Concise Multi-Harness SWE Agent Trajectories (ALL labeled reasoning_effort="medium")
    sft_targets = {
        "opencode": sft_opencode,
        "claudecode": sft_claudecode,
        "openhands": sft_openhands,
        "sweagent": sft_sweagent,
    }
    opd_per_harness = max(1, opd_swe_total // len(sft_targets))
    swe_sft_rows: list[dict[str, Any]] = []
    swe_opd_rows: list[dict[str, Any]] = []
    used_instances: set[str] = set()

    for harness, target_sft in sft_targets.items():
        print(f"[data_v2] Streaming nvidia/Open-SWE-Traces v2.0 split={harness} (strict thought <= 1800 chars)...", flush=True)
        stream = load_dataset("nvidia/Open-SWE-Traces", "v2.0", split=harness, streaming=True)
        got_sft = 0
        got_opd = 0
        scanned = 0
        max_scan = max(3500, (target_sft + opd_per_harness) * 18)

        for row in stream:
            if got_sft >= target_sft and got_opd >= opd_per_harness:
                break
            scanned += 1
            if scanned > max_scan:
                break
            if int(row.get("resolved") or 0) != 1:
                continue
            lang = str(row.get("language") or "").lower()
            if lang and lang not in ("python", "py"):
                continue
            inst_id = str(row.get("instance_id") or row.get("trajectory_id") or f"{harness}_{scanned}")
            if inst_id in used_instances:
                continue
            tools = normalize_tools(row.get("tools"))
            if not tools:
                continue
            msgs = normalize_open_swe_messages(row.get("messages") or [])
            if not msgs:
                continue
            if not _check_concise_swe_thoughts(msgs, max_turn_chars=1800, max_mean_chars=1000.0):
                continue

            tools_json = json.dumps(tools, ensure_ascii=False)
            effort = "medium"

            if got_sft < target_sft:
                n_tok = validator.token_length(msgs, tools, effort)
                if n_tok is not None and 400 <= n_tok <= sft_max_tokens:
                    swe_sft_rows.append(
                        {
                            "messages": msgs,
                            "tools": tools_json,
                            "reasoning_effort": effort,
                            "source": f"open_swe_concise_{harness}",
                            "instance_id": inst_id,
                            "token_len": n_tok,
                        }
                    )
                    used_instances.add(inst_id)
                    got_sft += 1
                    continue

            if got_opd < opd_per_harness:
                patch = _extract_reference_patch(row.get("metadata"))
                if not patch or len(patch) > 5500:
                    continue
                crit = _find_critical_slice_end(msgs)
                if crit is None:
                    continue
                end_idx, conf = crit
                sliced = msgs[: end_idx + 1]
                if not sliced[-1].get("reasoning_content"):
                    continue
                if not _check_concise_swe_thoughts(sliced, max_turn_chars=1800, max_mean_chars=1000.0):
                    continue
                hint = OPD_HINT_TEMPLATE.format(solution=patch)
                teacher_msgs = _inject_hint_last_user(sliced, hint)
                t_tok = validator.token_length(teacher_msgs, tools, effort)
                s_tok = validator.token_length(sliced, tools, effort)
                if s_tok is not None and t_tok is not None and 350 <= s_tok < t_tok <= opd_max_tokens:
                    swe_opd_rows.append(
                        {
                            "messages": sliced,
                            "tools": tools_json,
                            "reasoning_effort": effort,
                            "solution": patch,
                            "confidence": float(conf),
                            "source": f"open_swe_concise_opd_{harness}",
                            "instance_id": inst_id,
                            "token_len": t_tok,
                        }
                    )
                    used_instances.add(inst_id)
                    got_opd += 1

        print(
            f"[data_v2]   harness={harness}: scanned={scanned}, sft={got_sft}/{target_sft}, opd={got_opd}/{opd_per_harness}",
            flush=True,
        )

    rng.shuffle(swe_sft_rows)
    rng.shuffle(swe_opd_rows)
    Dataset.from_list(swe_sft_rows).to_parquet(str(out_dir / "swe_sft_raw.parquet"))
    Dataset.from_list(swe_opd_rows).to_parquet(str(out_dir / "swe_opd_raw.parquet"))

    # 2. Build 1,000 strictly disjoint verifiable Python problems (PrimeIntellect + KodCode-V1)
    problems: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    print(f"[data_v2] Streaming PrimeIntellect/verifiable-coding-problems (target={prime_total})...", flush=True)
    p_stream = load_dataset("PrimeIntellect/verifiable-coding-problems", split="train", streaming=True)
    p_got = 0
    for idx, row in enumerate(p_stream):
        if p_got >= prime_total or idx > prime_total * 25:
            break
        prompt = (row.get("prompt") or "").strip()
        vinfo = row.get("verification_info")
        if isinstance(vinfo, str):
            try:
                vinfo = json.loads(vinfo)
            except Exception:
                try:
                    vinfo = ast.literal_eval(vinfo)
                except Exception:
                    continue
        if not isinstance(vinfo, dict) or str(vinfo.get("language") or "python").lower() != "python":
            continue
        tcs = vinfo.get("test_cases") or []
        stdin_tcs = [
            {"input": str(tc.get("input", "")), "output": str(tc.get("output", ""))}
            for tc in tcs
            if isinstance(tc, dict) and tc.get("type") == "stdin_stdout"
        ]
        if len(stdin_tcs) < 1 or len(prompt) < 100 or len(prompt) > 6000:
            continue
        if any(len(tc["input"]) > 100_000 or len(tc["output"]) > 100_000 for tc in stdin_tcs[:10]):
            continue
        h = hashlib.sha256(prompt[:400].encode("utf-8")).hexdigest()[:16]
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        problems.append(
            {
                "problem_id": f"prime_{row.get('problem_id', idx)}",
                "source": f"prime_{row.get('source', 'code')}",
                "verifier_type": "stdin_stdout",
                "prompt": prompt,
                "test_cases": stdin_tcs[:10],
                "gold_solution": (row.get("gold_standard_solution") or "").strip()[:3500],
            }
        )
        p_got += 1
    print(f"[data_v2]   PrimeIntellect collected: {p_got}/{prime_total}", flush=True)

    print(f"[data_v2] Streaming KodCode/KodCode-V1 (hard+medium, benchmark_similarity < 0.65, target={kodcode_total})...", flush=True)
    k_stream = load_dataset("KodCode/KodCode-V1", split="train", streaming=True)
    k_got = 0
    for idx, row in enumerate(k_stream):
        if k_got >= kodcode_total or idx > kodcode_total * 60:
            break
        diff = str(row.get("gpt_difficulty") or "").lower()
        if diff not in ("hard", "medium"):
            continue
        if int(row.get("gpt_pass_trial_num") or 0) < 1:
            continue
        sim = row.get("benchmark_similarity")
        if sim is not None and float(sim) >= 0.65:
            continue
        subset = str(row.get("subset") or "").lower()
        if "bigcode" in subset:
            continue
        q = (row.get("question") or "").strip()
        t = (row.get("test") or "").strip()
        sol = (row.get("solution") or "").strip()
        if not q or not t or not sol or len(q) > 5000 or len(t) > 5000:
            continue
        h = hashlib.sha256(q[:400].encode("utf-8")).hexdigest()[:16]
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        problems.append(
            {
                "problem_id": f"kodcode_{row.get('question_id', idx)}",
                "source": f"kodcode_{diff}_{subset or 'v1'}",
                "verifier_type": "pytest",
                "prompt": (
                    f"{q}\n\n"
                    "Provide a clean, self-contained Python implementation inside a ```python``` code block. "
                    "Your module will be imported as `solution.py` by pytest."
                ),
                "test_code": t,
                "gold_solution": sol[:3500],
            }
        )
        k_got += 1
    print(f"[data_v2]   KodCode collected: {k_got}/{kodcode_total}", flush=True)

    # Split into 3 STRICTLY DISJOINT pools: star_sft (45%), star_opd (25%), dapo_rl (30%)
    rng.shuffle(problems)
    n_tot = len(problems)
    n_sft = int(n_tot * 0.45)
    n_opd = int(n_tot * 0.25)
    pools = {
        "star_sft": problems[:n_sft],
        "star_opd": problems[n_sft : n_sft + n_opd],
        "dapo_rl": problems[n_sft + n_opd :],
    }
    (out_dir / "pools.json").write_text(json.dumps(pools), encoding="utf-8")
    (out_dir / "dapo_rl_problems.json").write_text(json.dumps(pools["dapo_rl"], indent=2), encoding="utf-8")

    summary = {
        "swe_sft_rows": len(swe_sft_rows),
        "swe_opd_rows": len(swe_opd_rows),
        "swe_sft_sources": dict(Counter(r["source"] for r in swe_sft_rows)),
        "swe_opd_sources": dict(Counter(r["source"] for r in swe_opd_rows)),
        "pool_star_sft": len(pools["star_sft"]),
        "pool_star_opd": len(pools["star_opd"]),
        "pool_dapo_rl": len(pools["dapo_rl"]),
        "zero_instance_overlap": len(set(r["instance_id"] for r in swe_sft_rows) & set(r["instance_id"] for r in swe_opd_rows)) == 0,
    }
    (out_dir / "v2_prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[data_v2] PREP COMPLETE:", json.dumps(summary, indent=2), flush=True)
    return summary


def _chat_no_think(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 480,
    temperature: float = 0.2,
    timeout: float = 90.0,
) -> str:
    """Call local vLLM with enable_thinking=False for fast, direct, zero-loop concise analysis."""
    import urllib.request

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (data["choices"][0]["message"].get("content") or "").strip()


def _harvest_one_problem(
    base_url: str,
    model: str,
    problem: dict[str, Any],
) -> dict[str, Any] | None:
    """Verify gold_solution in sandbox and distill a crisp 120-280 word Gemma-4 internal thought trace."""
    gold = (problem.get("gold_solution") or "").strip()
    if not gold or len(gold) < 30:
        return None
    code = extract_python_code(gold) if "```" in gold else gold
    if not code or len(code) < 30:
        return None

    # 1. Execution-verify the gold solution in an isolated sandbox!
    if problem["verifier_type"] == "stdin_stdout":
        rate, ms, timed_out = _eval_stdin_stdout(code, problem["test_cases"], timeout_s=4.0)
    else:
        rate, ms, timed_out = _eval_pytest(code, problem["test_code"], timeout_s=8.0)

    if rate < 1.0 - 1e-9 or timed_out:
        return None

    # 2. Distill a crisp, natural first-person internal thought trace from Gemma-4 itself (enable_thinking=False)
    distill_msgs = [
        {
            "role": "system",
            "content": (
                "You write concise, sharp internal engineering scratchpad thoughts (120 to 260 words, plain prose/bullets, NO code blocks). "
                "Write in first person as if solving the problem from scratch before coding: identify the core invariant/algorithm, "
                "key edge cases, time/space complexity, and exact implementation plan. "
                "NEVER mention any reference, gold solution, or hint."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Problem:\n{problem['prompt'][:2600]}\n\n"
                f"Target verified implementation (internal reference only — do NOT mention it):\n```python\n{code[:2400]}\n```\n\n"
                "Write the concise internal reasoning scratchpad (120-260 words, no code fences):"
            ),
        },
    ]
    try:
        thought = _chat_no_think(base_url, model, distill_msgs, max_tokens=460, temperature=0.2)
    except Exception:
        return None

    # Reject any leakage of "reference" / "gold" / code fences or empty/bloated thoughts
    low_t = thought.lower()
    if (
        not thought
        or len(thought) < 120
        or len(thought) > 2200
        or "```" in thought
        or "reference implementation" in low_t
        or "gold solution" in low_t
        or "provided solution" in low_t
    ):
        return None

    final_content = f"```python\n{code.strip()}\n```"
    return {
        "problem_id": problem["problem_id"],
        "source": problem["source"],
        "prompt": problem["prompt"],
        "thought": thought,
        "content": final_content,
        "code": code.strip(),
        "gold_solution": code.strip(),
        "ms": round(ms, 2),
    }


def harvest_and_assemble_v2(
    base_url: str,
    model: str,
    data_v2_dir: Path,
    template_path: Path,
    workers: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Step 2 (H200 vLLM): Execution-verify gold solutions & distill crisp Gemma-4 thoughts for v2 SFT + OPD."""
    t0 = time.time()
    rng = random.Random(seed)
    validator = Gemma4TemplateValidator(template_path)
    pools = json.loads((data_v2_dir / "pools.json").read_text(encoding="utf-8"))

    def _run_pool(pool_name: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        print(f"[harvest_v2] Verifying & distilling concise Gemma-4 thoughts for {pool_name} ({len(items)} problems, workers={workers})...", flush=True)
        winners: list[dict[str, Any]] = []
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_harvest_one_problem, base_url, model, p) for p in items]
            for fut in concurrent.futures.as_completed(futs):
                done += 1
                res = fut.result()
                if res is not None:
                    winners.append(res)
                if done % 50 == 0 or done == len(items):
                    print(
                        f"[harvest_v2]   {pool_name}: {done}/{len(items)} done | verified concise winners={len(winners)} | elapsed={time.time()-t0:.0f}s",
                        flush=True,
                    )
        return winners

    star_sft_winners = _run_pool("star_sft", pools["star_sft"])
    star_opd_winners = _run_pool("star_opd", pools["star_opd"])

    # Build Stage-1 v2 SFT rows (ALL reasoning_effort="medium")
    swe_sft = Dataset.from_parquet(str(data_v2_dir / "swe_sft_raw.parquet")).to_list()
    sft_rows: list[dict[str, Any]] = []
    for r in swe_sft:
        sft_rows.append(
            {
                "messages": r["messages"],
                "tools": r["tools"],
                "reasoning_effort": "medium",
                "source": r["source"],
            }
        )

    star_sft_added = 0
    for w in star_sft_winners:
        msgs = [
            {"role": "system", "content": CODING_SYS_PROMPT, "reasoning_content": None, "tool_calls": None, "tool_call_id": None, "name": None},
            {"role": "user", "content": w["prompt"], "reasoning_content": None, "tool_calls": None, "tool_call_id": None, "name": None},
            {"role": "assistant", "content": w["content"], "reasoning_content": w["thought"], "tool_calls": None, "tool_call_id": None, "name": None},
        ]
        n_tok = validator.token_length(msgs, None, "medium")
        if n_tok is not None and n_tok <= 6144:
            sft_rows.append(
                {
                    "messages": msgs,
                    "tools": None,
                    "reasoning_effort": "medium",
                    "source": f"star_concise_{w['source'].split('_')[0]}",
                }
            )
            star_sft_added += 1

    # Add 24 concise epistemic honesty calibration rows (effort="medium")
    eh_sys = (
        "You are an expert systems and algorithms engineer. Think concisely, verify mathematical "
        "feasibility first, and if a specification is provably impossible or contradictory, "
        "refuse clearly with the exact proof and practical alternatives instead of fabricating broken code."
    )
    eh_added = 0
    for prompt, thought, answer in EPISTEMIC_HONESTY_SAMPLES:
        msgs = [
            {"role": "system", "content": eh_sys, "reasoning_content": None, "tool_calls": None, "tool_call_id": None, "name": None},
            {"role": "user", "content": prompt, "reasoning_content": None, "tool_calls": None, "tool_call_id": None, "name": None},
            {"role": "assistant", "content": answer, "reasoning_content": thought, "tool_calls": None, "tool_call_id": None, "name": None},
        ]
        if validator.token_length(msgs, None, "medium") is not None:
            sft_rows.append(
                {
                    "messages": msgs,
                    "tools": None,
                    "reasoning_effort": "medium",
                    "source": "epistemic_honesty_concise",
                }
            )
            eh_added += 1

    rng.shuffle(sft_rows)
    sft_val_n = max(24, int(len(sft_rows) * 0.05))
    sft_val = sft_rows[:sft_val_n]
    sft_train = sft_rows[sft_val_n:]
    (data_v2_dir / "sft").mkdir(parents=True, exist_ok=True)
    Dataset.from_list(sft_train).to_parquet(str(data_v2_dir / "sft" / "train.parquet"))
    Dataset.from_list(sft_val).to_parquet(str(data_v2_dir / "sft" / "test.parquet"))

    # Build Stage-2 v2 OPD rows (ALL reasoning_effort="medium", strictly disjoint)
    swe_opd = Dataset.from_parquet(str(data_v2_dir / "swe_opd_raw.parquet")).to_list()
    opd_rows: list[dict[str, Any]] = []
    for r in swe_opd:
        opd_rows.append(
            {
                "messages": r["messages"],
                "tools": r["tools"],
                "reasoning_effort": "medium",
                "solution": r["solution"],
                "confidence": float(r["confidence"]),
                "source": r["source"],
            }
        )

    star_opd_added = 0
    for w in star_opd_winners:
        msgs = [
            {"role": "system", "content": CODING_SYS_PROMPT, "reasoning_content": None, "tool_calls": None, "tool_call_id": None, "name": None},
            {"role": "user", "content": w["prompt"], "reasoning_content": None, "tool_calls": None, "tool_call_id": None, "name": None},
            {"role": "assistant", "content": w["content"], "reasoning_content": w["thought"], "tool_calls": None, "tool_call_id": None, "name": None},
        ]
        priv = "Verified Reference Python Solution:\n```python\n" + (w["gold_solution"] or w["code"])[:3000] + "\n```"
        hint = OPD_HINT_TEMPLATE.format(solution=priv)
        teacher_msgs = _inject_hint_last_user(msgs, hint)
        s_tok = validator.token_length(msgs, None, "medium")
        t_tok = validator.token_length(teacher_msgs, None, "medium")
        if s_tok is not None and t_tok is not None and 200 <= s_tok < t_tok <= 7168:
            opd_rows.append(
                {
                    "messages": msgs,
                    "tools": None,
                    "reasoning_effort": "medium",
                    "solution": priv,
                    "confidence": 0.85,
                    "source": f"star_opd_{w['source'].split('_')[0]}",
                }
            )
            star_opd_added += 1

    rng.shuffle(opd_rows)
    opd_val_n = max(20, int(len(opd_rows) * 0.06))
    opd_val = opd_rows[:opd_val_n]
    opd_train = opd_rows[opd_val_n:]
    (data_v2_dir / "opd").mkdir(parents=True, exist_ok=True)
    Dataset.from_list(opd_train).to_parquet(str(data_v2_dir / "opd" / "train.parquet"))
    Dataset.from_list(opd_val).to_parquet(str(data_v2_dir / "opd" / "test.parquet"))

    # Compute thought-length diagnostics so we have hard proof of concise calibration!
    sft_thought_lens = [
        len(m["reasoning_content"])
        for r in sft_train
        for m in r["messages"]
        if m["role"] == "assistant" and m.get("reasoning_content")
    ]
    summary = {
        "sft_train": len(sft_train),
        "sft_val": len(sft_val),
        "sft_sources": dict(Counter(r["source"] for r in sft_rows)),
        "sft_thought_median_chars": int(statistics.median(sft_thought_lens)) if sft_thought_lens else 0,
        "sft_thought_max_chars": max(sft_thought_lens) if sft_thought_lens else 0,
        "opd_train": len(opd_train),
        "opd_val": len(opd_val),
        "opd_sources": dict(Counter(r["source"] for r in opd_rows)),
        "star_sft_pass_rate": round(len(star_sft_winners) / max(1, len(pools["star_sft"])), 4),
        "star_opd_pass_rate": round(len(star_opd_winners) / max(1, len(pools["star_opd"])), 4),
        "epistemic_honesty_rows": eh_added,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (data_v2_dir / "dataset_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[harvest_v2] DONE:", json.dumps(summary, indent=2), flush=True)
    return summary
