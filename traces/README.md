# Traces

Every trace is a CSV with `id,arrival,prompt_len,output_len`. Lines starting with `#` are comments.
`arrival` is a scheduler step, not a time. `prompt_len` and `output_len` are token counts, and
the total never exceeds 2048. A trace without an `arrival` column gets seeded Poisson arrivals
from `replay --rate`.

| File | Requests | Made by | Purpose |
|---|---|---|---|
| `lmsys_500.csv` | 500 | `scripts/extract_lmsys_lengths.py` | Real length distribution from LMSYS-Chat-1M |
| `lmsys_5000.csv` | 5000 | `scripts/extract_lmsys_lengths.py -n 5000 --seed 760` | Larger LMSYS sample for the stretch studies |
| `synthetic_uniform.csv` | 200 | `scripts/make_synthetic_traces.py` | Similar-sized requests (about 256 prompt, 128 output), Poisson arrivals at 0.5 per step |
| `synthetic_mixed.csv` | 200 | `scripts/make_synthetic_traces.py` | 85% short, 15% long (800-1500 prompt, 300-500 output), arrivals at 0.4 per step |
| `demo.csv` | 24 | `scripts/make_synthetic_traces.py` | Small trace for the live demo, runs in about 300 steps |
| `hand_basic.csv` | 3 | `scripts/make_synthetic_traces.py` | The worked example of `docs/DESIGN.md` section 4, pool of 5 pages |

## Pool sizes

A page holds 16 tokens, so a request of `n` tokens needs `ceil(n / 16)` pages. Replaying each
trace with the simple scheduler of `DESIGN.md` gave these peak demands and eviction counts
(evict-newest / evict-largest):

| Trace | Pools with pressure | Pool with no eviction |
|---|---|---|
| `synthetic_uniform.csv` | 256, 512, 1024 pages: 86/61, 70/58, 45/48 evictions | 2048 pages (peak use 1704) |
| `synthetic_mixed.csv` | 400, 800, 1200, 2000 pages: 73/49, 61/37, 46/21, 17/13 evictions | above 2000 pages |
| `demo.csv` | recommended 60 pages: 6/5 evictions in 287/315 executed steps (last step 290/318) | |

Evict-largest regenerates more tokens on the mixed trace because it throws away the long caches.

## LMSYS-Chat-1M lengths

`lmsys_500.csv` and `lmsys_5000.csv` hold token counts only, with no text, conversation IDs or model names. The
dataset's license does not allow redistribution, so the parquet source stays out of the repository.
The header records the source shard (`train-00000-of-00006`), tokenizer (`tiktoken:gpt2`), seed
(759 and 760 respectively), context cap (2048) and how many conversations were skipped or capped
(15 and 13 for `lmsys_500.csv`, 81 and 161 for `lmsys_5000.csv`). The two files use different seeds, so
neither is a subset of the other. From the script's
docstring:

- `prompt_len` is the tokens of every message before the final assistant reply.
- `output_len` is the tokens of the final assistant reply.
- Each message is tokenized separately with no chat-template tokens.
- If the total exceeds the cap, `output_len` is limited to `cap - 1` first, then the oldest prompt
  tokens are dropped.
- Conversations with no final assistant reply, or an empty prompt or reply, are skipped and
  replaced by the next one in the seeded order.
- The extra `turns` column is the number of user messages in the conversation.
- It has no `arrival` column.

## Regenerating

```
python scripts/make_synthetic_traces.py        # seeded, gives the same files every time
python scripts/extract_lmsys_lengths.py <parquet files>   # needs the local dataset
python scripts/extract_lmsys_lengths.py -n 5000 --seed 760 -o traces/lmsys_5000.csv <parquet files>
```
