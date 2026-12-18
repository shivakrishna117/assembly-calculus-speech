"""
ac.py: a minimal NumPy implementation of the Assembly Calculus projection operation.

Model (Papadimitriou, Vempala, Mitropolsky, Collins, Maass, PNAS 2020):
  * A brain area A has n excitatory neurons with random recurrent synapses: each
    directed edge i -> j exists independently with probability p (Erdos-Renyi G(n, p)).
  * A stimulus S is a set of k neurons outside A, each with random synapses into A
    (again probability p per pair).
  * Time is discrete. In each step only the k neurons of A with the largest total synaptic
    input fire (the "k-cap", a stand-in for inhibition).
  * Hebbian plasticity: if neuron i fires at step t and neuron j fires at step t+1, the
    weight of synapse i -> j is multiplied by (1 + beta).

Projection: fire S repeatedly into A. The set of winners changes at first, then settles on a
stable set of k neurons, the assembly that represents S. Two signs of convergence:
  * overlap between consecutive winner sets goes to k (fraction 1.0);
  * the "support" (all neurons that have ever fired in A) stops growing.
"""
import numpy as np


class Area:
    """One brain area with recurrent connections and k-cap firing."""

    def __init__(self, n, k, p, beta, rng):
        self.n, self.k, self.p, self.beta = n, k, p, beta
        self.rng = rng
        # W[i, j] = weight of synapse i -> j (0 means no synapse).
        self.W = (rng.random((n, n)) < p).astype(np.float32)
        np.fill_diagonal(self.W, 0.0)
        self.winners = np.array([], dtype=int)

    def cap(self, inputs):
        """Return the indices of the k neurons with the largest input (ties broken randomly)."""
        noise = self.rng.random(inputs.shape) * 1e-6
        return np.argpartition(-(inputs + noise), self.k)[: self.k]


class Stimulus:
    """A set of k firing neurons outside the area, with random synapses into it."""

    def __init__(self, k, n_target, p, rng):
        self.k = k
        self.W = (rng.random((k, n_target)) < p).astype(np.float32)


def project(area, stim, rounds=20, plastic=True, active=None):
    """
    Fire `stim` into `area` for `rounds` steps.

    active: optional boolean mask over the stimulus neurons; only those fire
            (used to test recall from a partial stimulus).
    Returns a dict with the winner set at each step, step-to-step overlap and support size.
    """
    if active is None:
        active = np.ones(stim.k, dtype=bool)
    history, overlaps, support = [], [], []
    seen = set()
    prev = np.array([], dtype=int)
    for _ in range(rounds):
        inp = stim.W[active].sum(axis=0)
        if prev.size:
            inp = inp + area.W[prev].sum(axis=0)
        new = area.cap(inp)
        if plastic:
            # Stimulus neurons fired at t, winners fire at t+1.
            stim.W[np.ix_(np.flatnonzero(active), new)] *= 1.0 + area.beta
            if prev.size:
                area.W[np.ix_(prev, new)] *= 1.0 + area.beta
        if prev.size:
            overlaps.append(len(np.intersect1d(prev, new)) / area.k)
        seen.update(new.tolist())
        support.append(len(seen))
        history.append(new)
        prev = new
    area.winners = prev
    return {"history": history, "overlap": np.array(overlaps), "support": np.array(support)}


def complete_from_fraction(area, assembly, frac, rounds=5, rng=None):
    """
    Pattern completion inside the area: fire only a random fraction of an existing assembly
    (no stimulus, no plasticity) and let the recurrent weights run. Returns the overlap of
    the final winners with the full assembly.
    """
    rng = rng or np.random.default_rng(0)
    m = max(1, int(round(frac * len(assembly))))
    prev = rng.choice(assembly, size=m, replace=False)
    for _ in range(rounds):
        prev = area.cap(area.W[prev].sum(axis=0))
    return len(np.intersect1d(prev, assembly)) / area.k


def jaccard(a, b):
    a, b = set(np.asarray(a).tolist()), set(np.asarray(b).tolist())
    return len(a & b) / len(a | b)
