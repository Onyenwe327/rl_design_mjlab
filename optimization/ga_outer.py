"""
optimization/ga_outer.py
========================
Single-variable Genetic Algorithm for mjlab link-length optimisation.

Search variable:
    link_length  ∈ [L_MIN, L_MAX]

Run:
    python -m optimization.ga_outer

The GA drives the mjlab + RSL-RL `train_and_eval` pipeline.
Each genome is a single float (link_length), trained independently.
"""

from __future__ import annotations

import os
import sys
import random
import pickle
import time
import warnings
import logging
from typing import Dict, Any

# ── Suppress noisy framework warnings ──────────────────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore", message=".*NaN.*")
logging.getLogger("rsl_rl").setLevel(logging.WARNING)
# ───────────────────────────────────────────────────────────────────────────

from deap import base, creator, tools

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pipeline.train_and_eval import train_and_eval
from pipeline.param_schema   import L_MIN, L_MAX

# ─────────────────────────────────────────────────────────────────────────────
# GA hyper-parameters  (tune as needed)
# ─────────────────────────────────────────────────────────────────────────────
POP_SIZE        = 10           # population size
N_GEN           = 9            # number of GA generations
CXPB            = 0.7          # crossover probability
MUTPB           = 0.3          # mutation probability
CHECKPOINT_PATH = "ga_ckpt_mjlab_singlevar.pkl"

# Training budget per genome  (reduce for faster iteration)
TOTAL_TIMESTEPS = 50_000_000
NUM_ENVS        = 2048
DEVICE          = "cuda:0"     # change to "cpu" for macOS eval

# ─────────────────────────────────────────────────────────────────────────────
# 1.  DEAP setup
# ─────────────────────────────────────────────────────────────────────────────
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
toolbox.register("attr_link", random.uniform, L_MIN, L_MAX)

def _create_individual():
    return creator.Individual([toolbox.attr_link()])

toolbox.register("individual", _create_individual)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Genome helpers
# ─────────────────────────────────────────────────────────────────────────────

def genome_to_params(ind: list) -> Dict[str, Any]:
    L = float(ind[0])
    L = max(L_MIN, min(L_MAX, L))          # clamp
    return {"link_length": round(L, 3)}


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Evaluation function  (called by DEAP)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_genome(ind) -> tuple:
    params = genome_to_params(ind)
    L      = params["link_length"]
    t0     = time.time()

    print(f"  → Evaluating L={L:.3f} ...", flush=True)

    try:
        score = train_and_eval(
            params,
            total_timesteps = TOTAL_TIMESTEPS,
            num_envs        = NUM_ENVS,
            device          = DEVICE,
            save_artifacts  = True,
            silent          = True,   # suppress RSL-RL iteration tables during GA
        )
    except Exception as e:
        print(f"  [Error] {e}")
        score = -1e9

    dt = time.time() - t0
    print(f"  ✓ Score={score:8.2f} | L={L:.3f} | Time={dt:.1f}s", flush=True)
    return (score,)


toolbox.register("evaluate", evaluate_genome)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Genetic operators
# ─────────────────────────────────────────────────────────────────────────────

# Blend crossover for continuous genomes
toolbox.register("mate", tools.cxBlend, alpha=0.5)

def _mutate_single(ind, mu: float = 0.0, sigma: float = 0.025, indpb: float = 0.5):
    """Gaussian mutation with clamping."""
    if random.random() < indpb:
        ind[0] += random.gauss(mu, sigma)
        ind[0]  = round(ind[0], 3)
        ind[0]  = max(L_MIN, min(L_MAX, ind[0]))
    return (ind,)

toolbox.register("mutate", _mutate_single)
toolbox.register("select", tools.selTournament, tournsize=3)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Main evolution loop
# ─────────────────────────────────────────────────────────────────────────────

def main():
    random.seed(42)
    global_t0 = time.time()

    # ── Initialise population ─────────────────────────────────────────────
    print("Initialising population …")
    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(3)

    # ── Generation 0: evaluate all individuals ────────────────────────────
    print(f"\n=== Generation 0 (Initial Population) ===")
    fitnesses = list(map(toolbox.evaluate, pop))
    for ind, fit in zip(pop, fitnesses):
        ind.fitness.values = fit
    hof.update(pop)

    fits    = [ind.fitness.values[0] for ind in pop]
    elapsed = time.time() - global_t0
    print(f"  Stats → Max={max(fits):.2f}  Avg={sum(fits)/len(fits):.2f}")
    print(f"  Elapsed: {elapsed/60:.1f} min\n")

    # ── Evolution ─────────────────────────────────────────────────────────
    for gen in range(1, N_GEN + 1):
        print(f"=== Generation {gen}/{N_GEN} ===")

        # Select parents & clone
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))

        # Crossover
        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < CXPB:
                toolbox.mate(c1, c2)
                del c1.fitness.values
                del c2.fitness.values

        # Mutation
        for mutant in offspring:
            if random.random() < MUTPB:
                toolbox.mutate(mutant)
                del mutant.fitness.values

        # Evaluate only stale individuals
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        if invalid:
            print(f"  Evaluating {len(invalid)} new individual(s) …")
            for ind, fit in zip(invalid, map(toolbox.evaluate, invalid)):
                ind.fitness.values = fit

        # Replace population
        pop[:] = offspring
        hof.update(pop)

        # Checkpoint
        with open(CHECKPOINT_PATH, "wb") as f:
            pickle.dump({"pop": pop, "gen": gen, "hof": hof}, f)

        fits    = [ind.fitness.values[0] for ind in pop]
        elapsed = time.time() - global_t0
        print(f"  Gen {gen} Stats → Max={max(fits):.2f}  Avg={sum(fits)/len(fits):.2f}")
        print(f"  Total elapsed: {elapsed/60:.1f} min\n")

    # ── Summary ───────────────────────────────────────────────────────────
    total_time = time.time() - global_t0
    print("=" * 60)
    print("Evolution complete!")
    print(f"Total time: {total_time/60:.1f} min  ({total_time:.0f} s)")
    print("\nHall of Fame:")
    for rank, ind in enumerate(hof, 1):
        p = genome_to_params(ind)
        print(f"  Rank {rank}: Score={ind.fitness.values[0]:.2f}  Params={p}")
    print("=" * 60)


if __name__ == "__main__":
    main()