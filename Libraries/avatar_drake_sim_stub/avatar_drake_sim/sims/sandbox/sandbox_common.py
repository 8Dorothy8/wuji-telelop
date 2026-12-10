"""PLACEHOLDER for the lab's avatar_drake_sim (Toby's Drake simulator), which isn't installed here.

diffusion_policy imports this at the top of its training loop and implicit model, but plain diffusion
BC on real-robot data only touches these few bookkeeping values. Installing the real avatar_drake_sim
replaces this package. Simulator rollouts will NOT work with the placeholder.
"""
from types import SimpleNamespace

DIFFICULTY_SCALE = 1.0      # curriculum difficulty (sim only)
NB_PARALLEL_ENVS = 1        # parallel sim environments (sim only)
CURRENT_PARAMS = SimpleNamespace(rl_step=0)   # the trainer writes the step count here
