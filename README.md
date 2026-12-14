# Subsecond M4 (`subsecond-m4`)

**Apple9 (M4 Pro / M4 Max) Metal port & agent-serving fork of [DankAttn](https://github.com/Dankpaws/DankAttn)** — running **`Qwen4-35B-A3B`** at **96 tok/s typical (155.3 tok/s peak)** on a single **64 GB Mac mini M4 Pro**, completely offline, with **256K context**, **bit-exact speculative decoding**, and **0 broken tool calls**.

Full technical writeup, methodology, and head-to-head caveats: **[metaxito.com/research/02-subsecond-qwen4/](https://metaxito.com/research/02-subsecond-qwen4/)**

<p align="center">
  <img src="assets/subsecond-v1-story.png" width="44%" alt="Subsecond optimization curve: 25 to 96 tok/s on Mac mini M4 Pro 64 GB" />
  <img src="assets/subsecond-v1-card.png" width="44%" alt="Subsecond v1 spec and benchmark card" />
</p>

## Latest update: v015 (14 Dec 2026)

<p align="center">
  <img src="assets/subsecond-v015-update.png" width="44%" alt="Subsecond v015 update on M4 Pro 64 GB: typical 93 to 96 tok/s (+3.4%), coding 143 to 155 (+8.5%), tool calls 115 to 121 (+4.7%), 32K context 100 to 103 (+3.1%)" />
</p>

One more day of kernel work, same output token for token (26/26 id check, HumanEval+ 164/164 and the 50-request tool probe 50/50 identical to v014):

| Area | v014 → v015 (tok/s) | Update | Since day 1 (25.2 tok/s) |
|---|---|---|---|
| Typical (7 prompts, 2K–32K) | 93.3 → **96.5** | **+3.4%** | +283% |
| Coding (HumanEval+, greedy, think off) | 143.1 → **155.3** | **+8.5%** | +516% |
| Tool calls (constrained) | 115.3 → **120.7** | **+4.7%** | +379% |
| Long context (32K prompt) | 99.5 → **102.6** | **+3.1%** | +307% |

What changed: [`09`](patches/09-w4s-moe-skip-dead-block.patch) the MoE verify step skips empty expert blocks (found while auditing [Splash](https://github.com/incoai/splash)), [`10`](patches/10-attn-rows-f32-split-join.patch) parallel split-K matmul join from [DankAttn PR #10](https://github.com/Dankpaws/DankAttn/pull/10) plus f32 attention tiles, [`11`](patches/11-drafter-attn-mma-topk16.patch) drafter attention on the matrix units and an exact faster top-16 (idea from the same Splash audit). "Since day 1" is against the exact M4 baseline without speculation (24.8 / 25.6 tok/s on the 2K / 8K gate prompts); that baseline was not run per area. Day report: [metaxito.com/research/02-subsecond-qwen4/#update-2026-12-14](https://metaxito.com/research/02-subsecond-qwen4/#update-2026-12-14).

---

## What's in this repo

Upstream `DankAttn` (`c63ef61`, MIT) assumed M5 NAX cooperative-tensor register layouts for `matmul2d`, producing scrambled logits (`nll = 13.23`) on M4 Pro's Apple9 GPU. This repository contains the full buildable Apple9 tree **plus** every individual patch cleanly separated in [`patches/`](patches/) so upstream maintainers and other Apple Silicon builders can inspect or cherry-pick any change:

| Patch | What it does |
|---|---|
| [`01-apple9-metal-kernels.patch`](patches/01-apple9-metal-kernels.patch) | Apple9 `matmul2d` layout fix, fused `wb`/`xa` unpack, Apple9 MMA dense & MoE prefill (`mmp`/`mmpg`), hybrid MTL4 prefill / MTL3+spin decode, `attn_sg`, `W8D` load repacking, operand-swapped `W4S` MoE kernels with fused SwiGLU, GDN row-block prefill. |
| [`02-df2sched-apple9-prior.patch`](patches/02-df2sched-apple9-prior.patch) | Replaces M5 Ultra verify-cost priors in `Df2Sched` with measured Apple9 timings (`19.2 / 35.3 ms`, `λ = 0.09`). |
| [`03-ssd-prefix-spec.patch`](patches/03-ssd-prefix-spec.patch) | Persists & validates the ~10 MB DFlash2 context ring across SSD prefix-cache restores (`0% → 91.4%+` hit rate, `31–36 ms` restore). |
| [`04-prefill-ckpt.patch`](patches/04-prefill-ckpt.patch) | Saves an off-grid checkpoint at the end of each prompt prefill so OpenAI clients that strip `reasoning_content` still hit `92.8%` reuse (`5.06 s → 1.76 s` median TTFT). |
| [`05-tool-name-mask.patch`](patches/05-tool-name-mask.patch) | Replaces a 248K-vocab Python scan in non-strict tool parameter-name grammar states with precomputed token classes (`~0.4 s → ~1 ms`, jumping constrained tool decode `79–88 → 113–116 tok/s`). |
| [`06-drafter-penalty.patch`](patches/06-drafter-penalty.patch) | Passes `frequency_penalty` / `presence_penalty` bias into the DFlash2 drafter selector. |
| [`07-tool-calls.patch`](patches/07-tool-calls.patch) | Coerces `"True"`/`"False"` tool arguments to real JSON booleans (`0/50` string booleans), wires `strict` in `/v1/messages`, and strips `strict` from prompt JSON. |
| [`08-keep-alive.patch`](patches/08-keep-alive.patch) | Sets uvicorn `timeout_keep_alive=600` to stop socket drops during long agent tool runs. |
| [`09-w4s-moe-skip-dead-block.patch`](patches/09-w4s-moe-skip-dead-block.patch) | v015: grouped W4S MoE in the verify step runs only the live 8-row block when an expert's rows fit in one (verify `M` 9–16: `50.96 → 44.05 ms` at `M=9`). Bit-exact. |
| [`10-attn-rows-f32-split-join.patch`](patches/10-attn-rows-f32-split-join.patch) | v015: parallel split-K join in the `mm2` matmuls ([DankAttn PR #10](https://github.com/Dankpaws/DankAttn/pull/10)) + K/V attention tiles staged as f32 once per tile. Bit-exact. |
| [`11-drafter-attn-mma-topk16.patch`](patches/11-drafter-attn-mma-topk16.patch) | v015: DFlash2 drafter attention on f16 matrix units (`0.546 → 0.267 ms`/round) + exact two-pass top-16 (`0.202 → 0.090 ms`). Drafts byte-identical. |

Also included:
- [`bin/subsecond-m4-v1`](bin/subsecond-m4-v1) — launch script with our verified Apple9 environment flags + `THINK_BUDGET=8192`.
- [`bench/subsecond/v1_data.json`](bench/subsecond/v1_data.json) & [`bench/subsecond/render_cards.py`](bench/subsecond/render_cards.py) — canonical benchmark archive and reproducible card generator.
- [`README.upstream.md`](README.upstream.md) — original upstream DankAttn README.

---

## Quickstart (Apple Silicon M4 Pro / M4 Max, macOS + Metal 4 + Xcode CLT)

```sh
# 1. Clone and build the native C++20 / Metal binary
git clone https://github.com/metaxito/subsecond-m4.git
cd subsecond-m4
sh build.sh

# 2. Set up the server Python environment
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 3. Download the calibrated Qwen4-35B-A3B W4-g64 pack (~33 GB)
#    (W4-g64 routed MoE experts, W8-g128 dense projections, 4-bit SSD-mmapped 20.5B PLE n-gram table, RadixArk DFlash2)
#    Place it at ~/models/pack-qwen4-35b-w4g64 (or pass --pack /path/to/pack)

# 4. Run the OpenAI & Anthropic-compatible local server
chmod +x bin/subsecond-m4-v1
./bin/subsecond-m4-v1 --port 8080 --cap 65536
```

---

## Verified Offline Benchmarks (Mac mini M4 Pro, 64 GB)

| Benchmark | Setup | Score | Speed / Latency |
|---|---|---|---|
| **Terminal-Bench 2.1** | 30 tasks, `pi`, 300 s timeout | **19/30 (63.3%)** *(v013)* | **84 tok/s** *(0.40 s TTFT, 90.4% cache reuse)* |
| **Tool Calling Probe** | 50 constrained & auto requests (v015) | **0/50 broken** | **116–125 tok/s** constrained |
| **HumanEval+** | Qwen card sampling (3 seeds) | **91.9%** *(152, 150, 150 / 164)* | **108–111 tok/s** |
| **HumanEval+** | Greedy (think on v014 / think off v015) | **92.1%** / **90.2%** | **118.2** / **155.3 tok/s** |
| **GPQA-Diamond** | Qwen card sampling (32K, force-close) | **85.9%** *(170/198; Qwen card 86.9%)* | **86.3 tok/s** |
| **GPQA-Diamond** | Greedy (8K force-close) | **81.8%** *(162/198 vs. 72.2% unforced)* | **93.2 tok/s** |
| **256K Long Context** | Single / multi-needle / multi-hop | **15/15** · **12/12** · **3/3** *(to 240K)* | **789–842 tok/s prefill** |
| **30-Minute Soak** | 220 mixed requests | **0 crashes · 0 pageouts** | 21/21 greedy canary exact |

**Memory transparency:** `RUSAGE_INFO_V4` `ri_phys_footprint` is `10.7 GiB` at 64K and `18.0 GiB` at 256K, excluding the `21.7 GB` file-backed `mmap` weight pack (**32–40 GB** total in use; 4× context from 64K → 256K costs only 1.7× runtime memory).

---

## Credits & License

- **Engine:** Derived from [Dankpaws/DankAttn](https://github.com/Dankpaws/DankAttn) (**MIT License** — see [`LICENSE`](LICENSE)).
- **Model & Drafter:** [Alibaba Qwen Team (`Qwen/Qwen4-35B-A3B`)](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [RadixArk (`Qwen4-35B-A3B-Dflash2`)](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (Apache 2.0).
- **Methodology & Inspirations:** [karpathy/autoresearch](https://github.com/karpathy/autoresearch), [lxe/inference-optimization](https://github.com/lxe/inference-optimization), [lotar/inkling-2-mini-rtx](https://github.com/lotar/inkling-2-mini-rtx), Thinking Machines' *Defeating Nondeterminism in LLM Inference*, AMD ATOM forced acceptance, kernel design ideas (no code) from [Magnitude](https://github.com/magnitudedev/magnitude) (prefill-attention launch shape, GDN row blocks) and from auditing [Splash](https://github.com/incoai/splash) (v015: MoE block skip, drafter attention on matrix units), the split-K join from [DankAttn PR #10](https://github.com/Dankpaws/DankAttn/pull/10), and head-to-head benchmarking against [Magnitude](https://github.com/magnitudedev/magnitude) and [nanoattention](https://github.com/justrach/nanoattention).
