# A104430: a(21) = 26532478039 and a(22) = 181214567892

Aaron MacDougall, 31 December 2026

[OEIS A104430](https://oeis.org/A104430) counts the ways to split 1, 2, ..., 4n into n arithmetic progressions of 4 terms each. On 30 December 2026 the entry listed a(0) to a(20). This repository computes the next two terms:

**a(21) = 26,532,478,039**

**a(22) = 181,214,567,892**

Each term was counted twice in full, with different search orders, and the two counts agree.

| term | run | program | search order | result | time on three RTX 2080 cards |
|---|---|---|---|---|---|
| a(21) | 1 | `apgpu.cu` | smallest or largest unused number, whichever has fewer options | 26532478039 | 31 min 45 s |
| a(21) | 2 | `apgpu_low.cu` | always the smallest unused number | 26532478039 | 44 min 15 s |
| a(22) | 1 | `apgpu.cu` | smallest or largest unused number, whichever has fewer options | 181214567892 | 4 h 20 min 37 s |
| a(22) | 2 | `apgpu_low.cu` | always the smallest unused number | 181214567892 | 6 h 28 min 33 s |

The totals for each card are in `results/a21.txt` and `results/a22.txt`. The second a(22) run was paused for about 4 minutes, and its time includes the pause. The work was split differently between the cards in the two runs, so the partial totals differ while the sums agree.

Run 1's program also gives the known values a(17) to a(20), including a(20) = 4216283527, found by Jeremia Passmore in October 2026. Run 2's program was checked on a(14), a(16) and a(17).

The two programs differ in two lines, which choose the number to place next. They share the rest of their code. So the agreement is strong evidence, but it is not a fully independent confirmation.

## Method

1. **Stage 1 (CPU).** A breadth-first search places progressions one at a time. Different placements often leave the same set of unused numbers, or its mirror image under x -> 4n+1-x. Such sets are merged and carry a multiplicity.
2. **Stage 2 (GPU).** Each remaining set is finished by depth-first search. The set is stored in three bit layouts: by position, by position mod 2 and by position mod 3. All possible common differences for a given number then come from ANDing three 32-bit words. Each card runs 47,104 searches at once, and unfinished searches are split up when the queue runs dry.

## Run it

This needs an NVIDIA card and the CUDA compiler `nvcc`.

```bash
./run.sh 18 200000            # a(18) = 129231034, a few seconds
./run.sh 21 1000000           # a(21), run 1
./run.sh 21 700000 apgpu_low  # a(21), run 2
./run.sh 22 1000000           # a(22), run 1
./run.sh 22 1000000 apgpu_low # a(22), run 2
```

The second number says how many sets stage 1 should produce before the GPU takes over. It affects the speed, not the answer. The script uses every card that `nvidia-smi` lists; for fewer, set `GPUS=1` and so on.

Without a GPU, small cases can be checked on the processor:

```bash
g++ -O3 -x c++ -DCPUTEST -o apcpu apgpu.cu && ./apcpu 14 5000 0 1 test   # sum=387057
```
