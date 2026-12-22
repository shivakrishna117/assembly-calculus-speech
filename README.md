# Assembly Calculus projection in NumPy, with a first look at speech

A small, from-scratch implementation of the **projection** operation of the Assembly
Calculus (Papadimitriou, Vempala, Mitropolsky, Collins and Maass, *Brain computation by
assemblies of neurons*, PNAS 2020), written to understand the model before applying it to
speech. About 100 lines of model code (`ac.py`) and one experiment script.

## The model in four lines

- A brain **area** is `n` neurons with random synapses (each `i -> j` present with probability `p`).
- A **stimulus** is `k` neurons outside the area with random synapses into it.
- Each step, only the **k neurons with the largest input fire** (k-cap, standing in for inhibition).
- **Hebbian plasticity:** if `i` fires at step t and `j` at step t+1, weight `i -> j` grows by a factor `(1 + beta)`.

**Projection** = fire the stimulus repeatedly. The winning set changes at first and then
locks onto a stable set of `k` neurons: the *assembly* for that stimulus.

## Results (n = 1000, k = 32, p = 0.05; `results.txt`)

| Experiment | Result |
|---|---|
| E1 Convergence | With plasticity (beta 0.05 to 0.2) the winners stabilise within 5 to 14 rounds and the support stops at 60 to 82 neurons. Without plasticity (beta = 0) nothing stabilises: overlap stays around 0.2 and the support keeps growing (194 after 20 rounds). ![](figures/e1_convergence.png) |
| E2 Recall from part of the stimulus | beta = 0.10: 50% / 30% of the stimulus brings back 100% / 94% of the assembly. beta = 0.05: 94% / 59%. Without learning: 12% / 16% (chance is 3%). |
| E3 Pattern completion | Firing 20 to 50% of the assembly recovers 94 to 100% of it at beta = 0.10, but only 28 to 38% at beta = 0.05. |
| E4 Two stimuli, one area (5 seeds) | beta = 0.05: the two assemblies overlap 3% (chance level), so separate stimuli get separate assemblies. beta = 0.10: they overlap 45%; the first assembly *captures* the second stimulus. |

**The trade-off:** stronger plasticity gives robust recall and completion, but in a small
area it also makes the first assembly absorb new stimuli. Weaker plasticity keeps stimuli
apart but forms weaker assemblies. The paper works with much larger areas (n up to 10^7),
where this tension is smaller. How it scales with n, and whether weight normalisation
removes it, is the obvious next question.

## A first speech experiment (E5)

319 unique Telugu clips (20 speakers; angry 96, happy 42, neutral 100, sad 81; labels from
the filename emotion codes; duplicates removed). Each clip becomes a 44-value feature vector
(mean and std of 20 MFCCs, RMS energy, median and spread of pitch). A random projection plus
k-cap turns that into a stimulus of `k` "sensory" neurons, which is projected into the area.

| Similarity (mean Jaccard overlap) | same emotion | different emotion |
|---|---|---|
| Stimuli | 0.039 | 0.027 |
| Assemblies | 0.026 | 0.024 (permutation p = 0.005) |
| Assemblies, by speaker | same speaker 0.034 | different speaker 0.024 |

**What this says:** one projection through a random area keeps only a faint trace of the
emotion structure in the input. The difference is statistically detectable but tiny.
**Speaker identity survives more strongly than emotion.** So a single static projection of
clip-level statistics is not a useful emotion representation. Speech is a sequence, and the
natural next step is the sequence operations of Dabagia, Papadimitriou and Vempala
("Computation with Sequences of Assemblies in a Model of the Brain", *Neural Computation*
37(1), 2025): frames → sequence of assemblies → read-out.

## Limitations

- Small areas (n = 1000), so finite-size effects (E4) are strong.
- One area, one operation (projection). No association, merge or sequences yet.
- E5 uses clip-level statistics, which throw away timing; one random encoding seed.

## Run

```bash
pip install numpy matplotlib librosa
python run_experiments.py --telugu-dir PATH_TO_TELUGU_WAVS   # omit the flag to skip E5
```

E1-E4 need no data. E5 needs the Telugu clips, which are not included. The results in `results.txt` are from a run in December 2026.
