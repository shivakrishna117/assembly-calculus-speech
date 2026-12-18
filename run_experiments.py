"""
run_experiments.py: sanity experiments for the projection operation in ac.py,
plus one small speech experiment.

  E1  Convergence: does repeated projection settle on a stable assembly?
  E2  Recall: after learning, does a partial stimulus (50%, 30%) bring back the same assembly?
      Compared with the same test on an area that never learned (plasticity off).
  E3  Pattern completion: does firing part of the assembly recover the rest?
  E4  Separation: do two different stimuli form different assemblies?
  E5  Speech: Telugu clips -> MFCC statistics -> stimulus (random projection + k-cap) -> assembly.
      Are assemblies of same-emotion clips more similar than different-emotion clips,
      and is that more or less so than for the stimuli themselves?

Usage:  python run_experiments.py [--telugu-dir PATH]
Writes figures/*.png and results.txt.
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ac import Area, Stimulus, project, complete_from_fraction, jaccard

N, K, P, BETA, ROUNDS = 1000, 32, 0.05, 0.05, 20
OUT = Path(__file__).parent
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
log_lines = []


def log(s=""):
    print(s)
    log_lines.append(s)


def e1_convergence(seed=0):
    log("E1 Convergence (n=%d, k=%d, p=%.2f)" % (N, K, P))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for beta in [0.0, 0.05, 0.10, 0.20]:
        rng = np.random.default_rng(seed)
        area, stim = Area(N, K, P, beta, rng), Stimulus(K, N, P, rng)
        r = project(area, stim, rounds=ROUNDS)
        ax[0].plot(range(2, ROUNDS + 1), r["overlap"], marker=".", label=f"beta={beta}")
        ax[1].plot(range(1, ROUNDS + 1), r["support"], marker=".", label=f"beta={beta}")
        log(f"  beta={beta:.2f}: final step overlap={r['overlap'][-1]:.2f}, "
            f"support={r['support'][-1]} neurons (k={K})")
    ax[0].set(xlabel="round", ylabel="overlap with previous round", title="Winners stabilise")
    ax[1].set(xlabel="round", ylabel="neurons that ever fired", title="Support stops growing")
    for a in ax:
        a.legend(frameon=False)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "e1_convergence.png", dpi=150)
    plt.close(fig)


def e2_recall(seed=1):
    log("\nE2 Recall from a partial stimulus (plasticity off during recall)")
    for beta, trained in [(0.05, True), (0.10, True), (0.05, False)]:
        rng = np.random.default_rng(seed)
        area, stim = Area(N, K, P, beta, rng), Stimulus(K, N, P, rng)
        r = project(area, stim, rounds=ROUNDS, plastic=trained)
        assembly = r["history"][-1]
        name = f"beta={beta:.2f}" if trained else "no learning"
        for frac in [0.5, 0.3]:
            mask = np.zeros(K, dtype=bool)
            mask[rng.choice(K, int(frac * K), replace=False)] = True
            rec = project(area, stim, rounds=5, plastic=False, active=mask)["history"][-1]
            log(f"  {name}: {int(frac*100)}% of stimulus -> "
                f"overlap with assembly {len(np.intersect1d(rec, assembly))/K:.2f}")
    log(f"  (chance overlap of two random k-sets = k/n = {K/N:.3f})")


def e3_completion(seed=2):
    log("\nE3 Pattern completion inside the area (no stimulus)")
    for beta in [0.05, 0.10]:
        rng = np.random.default_rng(seed)
        area, stim = Area(N, K, P, beta, rng), Stimulus(K, N, P, rng)
        assembly = project(area, stim, rounds=ROUNDS)["history"][-1]
        vals = [complete_from_fraction(area, assembly, f, rng=rng) for f in [0.5, 0.3, 0.2]]
        log(f"  beta={beta:.2f}: fire 50/30/20% of assembly -> recovered overlap "
            + " / ".join(f"{v:.2f}" for v in vals))


def e4_separation(seeds=range(5)):
    log("\nE4 Two different stimuli into the same area (mean over %d seeds)" % len(seeds))
    for beta in [0.05, 0.10]:
        ov, keep = [], []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            area = Area(N, K, P, beta, rng)
            s1, s2 = Stimulus(K, N, P, rng), Stimulus(K, N, P, rng)
            a1 = project(area, s1, rounds=ROUNDS)["history"][-1]
            a2 = project(area, s2, rounds=ROUNDS)["history"][-1]
            a1_again = project(area, s1, rounds=5, plastic=False)["history"][-1]
            ov.append(len(np.intersect1d(a1, a2)) / K)
            keep.append(len(np.intersect1d(a1, a1_again)) / K)
        log(f"  beta={beta:.2f}: overlap(assembly1, assembly2) = {np.mean(ov):.2f}; "
            f"assembly1 still recalled after learning s2 = {np.mean(keep):.2f}")
    log("  (low overlap = separate assemblies; with strong plasticity the first assembly")
    log("   captures the second stimulus)")


# ---------------------------------------------------------------- E5: speech
CODE2EMO = {"AN": "angry", "HA": "happy", "NU": "neutral", "SA": "sad"}


def load_telugu(telugu_dir, sr=16000):
    import hashlib
    import librosa
    rows, seen = [], set()
    for f in sorted(Path(telugu_dir).rglob("*.wav")):
        m = re.search(r"(SPK[MF]\d+)_V\d+_([A-Z]{2})\d", f.name)
        if not m or m.group(2) not in CODE2EMO:
            continue                          # label taken from the filename code, not the folder
        h = hashlib.md5(f.read_bytes()).hexdigest()
        if h in seen:
            continue                          # skip byte-identical duplicates
        seen.add(h)
        try:
            y, _ = librosa.load(f, sr=sr)
        except Exception:
            print(f"  skipping unreadable file {f.name}")
            continue
        y, _ = librosa.effects.trim(y, top_db=30)
        mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        rms = librosa.feature.rms(y=y)
        f0 = librosa.yin(y, fmin=70, fmax=400, sr=sr)
        feat = np.concatenate([mf.mean(1), mf.std(1), [rms.mean(), rms.std(),
                                                       np.median(f0), np.std(f0)]])
        rows.append((feat, CODE2EMO[m.group(2)], m.group(1)))
    X = np.array([r[0] for r in rows])
    return X, np.array([r[1] for r in rows]), np.array([r[2] for r in rows])


def within_between(sets, labels):
    w, b = [], []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            (w if labels[i] == labels[j] else b).append(jaccard(sets[i], sets[j]))
    return np.mean(w), np.mean(b)


def e5_speech(telugu_dir, seed=4, pool=1000):
    log("\nE5 Speech: Telugu clips -> stimulus -> assembly")
    X, y, spk = load_telugu(telugu_dir)
    log(f"  {len(y)} unique clips, {len(set(spk))} speakers, "
        + ", ".join(f"{e}={np.sum(y == e)}" for e in sorted(set(y))))
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    rng = np.random.default_rng(seed)
    # Stimulus encoding: random projection of the feature vector onto a pool of `pool`
    # sensory neurons, then k-cap -> the k most excited sensory neurons fire.
    R = rng.standard_normal((X.shape[1], pool)).astype(np.float32)
    stim_sets = [np.argpartition(-(x @ R), K)[:K] for x in X]
    # One shared random area; each clip is projected into its own copy (no cross-clip learning),
    # through a fixed random sensory->area synapse matrix.
    base = Area(N, K, P, BETA, rng)
    W_sens = (rng.random((pool, N)) < P).astype(np.float32)
    asm_sets = []
    for s in stim_sets:
        area = Area.__new__(Area)
        area.__dict__.update(base.__dict__)
        area.W = base.W.copy()
        stim = Stimulus.__new__(Stimulus)
        stim.k, stim.W = K, W_sens[s].copy()
        asm_sets.append(project(area, stim, rounds=10)["history"][-1])
    ws, bs = within_between(stim_sets, y)
    wa, ba = within_between(asm_sets, y)
    # Permutation test on the assembly within-minus-between gap.
    gap = wa - ba
    perm = [np.subtract(*within_between(asm_sets, rng.permutation(y))) for _ in range(200)]
    pval = (1 + np.sum(np.array(perm) >= gap)) / (1 + len(perm))
    log(f"  stimulus Jaccard: same emotion {ws:.3f}, different emotion {bs:.3f}")
    log(f"  assembly Jaccard: same emotion {wa:.3f}, different emotion {ba:.3f}  "
        f"(permutation p = {pval:.3f})")
    # Same-speaker vs different-speaker, to see how much of the similarity is speaker identity.
    wsp, bsp = within_between(asm_sets, spk)
    log(f"  assembly Jaccard: same speaker {wsp:.3f}, different speaker {bsp:.3f}")

    emos = sorted(set(y))
    M = np.zeros((len(emos), len(emos)))
    for a, ea in enumerate(emos):
        for b, eb in enumerate(emos):
            ia, ib = np.flatnonzero(y == ea), np.flatnonzero(y == eb)
            vals = [jaccard(asm_sets[i], asm_sets[j]) for i in ia for j in ib if i != j]
            M[a, b] = np.mean(vals)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    im = ax.imshow(M, cmap="Blues")
    ax.set_xticks(range(len(emos)), emos, rotation=30)
    ax.set_yticks(range(len(emos)), emos)
    for a in range(len(emos)):
        for b in range(len(emos)):
            ax.text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title("Mean assembly overlap (Jaccard)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG / "e5_emotion_overlap.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--telugu-dir", default=None,
                    help="folder of Telugu .wav files (searched recursively); skip E5 if omitted")
    args = ap.parse_args()
    e1_convergence()
    e2_recall()
    e3_completion()
    e4_separation()
    if args.telugu_dir:
        e5_speech(args.telugu_dir)
    (OUT / "results.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
