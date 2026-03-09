"""
mjlab_imports.py
================
Optional import shim for mjlab manager config types (ObsGroup, RewTerm, etc.).

NOTE: leg_env_mjlab.py does NOT use this module.  It overrides
ManagerBasedRlEnv methods directly, which is simpler and version-robust.

This file is kept for reference if you want to experiment with the
declarative manager-config approach in the future.

To use it:
    from mjlab_imports import configclass, ObsGroup, ObsTerm, RewTerm, DoneTerm
    @configclass
    class MyObsCfg:
        @configclass
        class PolicyCfg(ObsGroup):
            my_term = ObsTerm(func=some_fn)
        policy: PolicyCfg = field(default_factory=PolicyCfg)
"""

from __future__ import annotations

# ── @configclass ──────────────────────────────────────────────────────────────
try:
    from mjlab.utils import configclass
except ImportError:
    try:
        from mjlab.utils.configclass import configclass         # type: ignore
    except ImportError:
        import dataclasses as _dc
        def configclass(cls):                                    # type: ignore
            return _dc.dataclass(cls)

# ── Observation terms ─────────────────────────────────────────────────────────
try:
    from mjlab.managers import ObservationGroupCfg as ObsGroup
    from mjlab.managers import ObservationTermCfg  as ObsTerm
except ImportError:
    try:
        from mjlab.envs.managers import ObservationGroupCfg as ObsGroup  # type: ignore
        from mjlab.envs.managers import ObservationTermCfg  as ObsTerm   # type: ignore
    except ImportError:
        ObsGroup = object   # type: ignore
        ObsTerm  = object   # type: ignore

# ── Reward terms ──────────────────────────────────────────────────────────────
try:
    from mjlab.managers import RewardTermCfg as RewTerm
except ImportError:
    try:
        from mjlab.envs.managers import RewardTermCfg as RewTerm          # type: ignore
    except ImportError:
        RewTerm = object                                                   # type: ignore

# ── Termination terms ─────────────────────────────────────────────────────────
try:
    from mjlab.managers import TerminationTermCfg as DoneTerm
except ImportError:
    try:
        from mjlab.envs.managers import TerminationTermCfg as DoneTerm    # type: ignore
    except ImportError:
        DoneTerm = object                                                  # type: ignore

# ── time_out function ─────────────────────────────────────────────────────────
try:
    from mjlab.envs.mdp.terminations import time_out
except ImportError:
    try:
        from mjlab.envs.mdp import time_out                               # type: ignore
    except ImportError:
        def time_out(env, **_):                                            # type: ignore
            import torch
            return env.episode_length_buf >= env.max_episode_length

__all__ = ["configclass", "ObsGroup", "ObsTerm", "RewTerm", "DoneTerm", "time_out"]