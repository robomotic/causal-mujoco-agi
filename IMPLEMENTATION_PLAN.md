# Implementation Plan — MuJoCo Causal Ladder Environments

This document specifies the technical implementation structure for building the environments
described in `ENVIRONMENT_DESIGN.md`.

## Technology Stack

- **Physics Engine**: MuJoCo 3.x (via `mujoco` Python bindings)
- **Environment API**: Gymnasium (OpenAI Gym successor) — `gymnasium.Env`
- **Rendering**: MuJoCo's native renderer + optional video capture
- **Randomization**: Seeded `numpy.random.Generator` per episode
- **Configuration**: YAML/JSON per environment with difficulty presets

## Directory Structure

```
mujoco-causality/
├── README.md
├── ENVIRONMENT_DESIGN.md
├── IMPLEMENTATION_PLAN.md
├── pyproject.toml
├── requirements.txt
│
├── causal_env/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── base_env.py           # Abstract base with shared logic
│   │   ├── randomizer.py         # Randomization engine
│   │   ├── difficulty.py         # Difficulty curriculum controller
│   │   └── scoring.py            # Scoring metrics & CLS computation
│   │
│   ├── level1/
│   │   ├── __init__.py
│   │   ├── contingency_detection.py    # Env 1.1
│   │   ├── gaze_following.py           # Env 1.2
│   │   ├── pavlovian_cue.py            # Env 1.3
│   │   └── expectation_violation.py    # Env 1.4
│   │
│   ├── level2/
│   │   ├── __init__.py
│   │   ├── trap_tube.py                # Env 2.1
│   │   ├── aesop_fable.py              # Env 2.2
│   │   ├── rake_task.py                # Env 2.3
│   │   ├── a_not_b.py                  # Env 2.4
│   │   └── blicket_detector.py         # Env 2.5
│   │
│   ├── level3/
│   │   ├── __init__.py
│   │   ├── counterfactual_tool.py      # Env 3.1
│   │   ├── outcome_attribution.py      # Env 3.2
│   │   ├── regret_path.py              # Env 3.3
│   │   ├── broken_tool.py              # Env 3.4
│   │   └── invisible_displacement.py   # Env 3.5
│   │
│   ├── progressive/
│   │   ├── __init__.py
│   │   ├── support_task.py             # Env P.1
│   │   └── string_pulling.py          # Env P.2
│   │
│   └── assets/
│       ├── xml/                        # MuJoCo MJCF model files
│       │   ├── table.xml
│       │   ├── tube.xml
│       │   ├── objects/
│       │   │   ├── block.xml
│       │   │   ├── sphere.xml
│       │   │   └── tool.xml
│       │   ├── agents/
│       │   │   ├── humanoid_simple.xml
│       │   │   ├── hand.xml
│       │   │   └── gripper.xml
│       │   └── arenas/
│       │       ├── tabletop.xml
│       │       ├── maze.xml
│       │       └── platform.xml
│       └── textures/
│
├── evaluation/
│   ├── __init__.py
│   ├── ladder_score.py           # CLS computation
│   ├── causal_gap.py             # CausalGap metric
│   ├── run_benchmark.py          # Full benchmark runner
│   └── visualize.py              # Results visualization
│
├── configs/
│   ├── default.yaml              # Default configuration
│   ├── easy.yaml                 # d=0.0 preset
│   ├── medium.yaml               # d=0.5 preset
│   └── hard.yaml                 # d=1.0 preset
│
└── tests/
    ├── test_base_env.py
    ├── test_randomizer.py
    ├── test_level1/
    ├── test_level2/
    └── test_level3/
```

## Core Architecture

### Base Environment

```python
class CausalEnv(gymnasium.Env):
    """Abstract base class for all causal ladder environments."""
    
    # Pearl's level this environment tests
    causal_level: int  # 1, 2, or 3
    
    # Literature reference
    reference: str     # e.g., "Visalberghi & Limongelli (1994)"
    
    # Species that can solve this
    species_benchmark: list[str]  # e.g., ["human_adult", "chimpanzee"]
    
    def __init__(self, difficulty: float = 0.5, seed: int = None):
        self.randomizer = Randomizer(seed)
        self.difficulty = DifficultyController(difficulty)
        self._build_model()
    
    def _build_model(self):
        """Procedurally generate MuJoCo XML with randomized properties."""
        raise NotImplementedError
    
    def step(self, action):
        """Standard Gym step with causal scoring."""
        obs, reward, terminated, truncated, info = super().step(action)
        info["causal_score"] = self._compute_causal_score()
        return obs, reward, terminated, truncated, info
    
    def get_transfer_variant(self) -> "CausalEnv":
        """Return a transfer condition variant of this environment.
        Critical for L2+ evaluation — tests whether learning transfers
        beyond the specific training configuration."""
        raise NotImplementedError
    
    def get_causal_score(self) -> dict:
        """Return the multi-dimensional causal score."""
        return {
            "association": self._score_association(),
            "intervention": self._score_intervention(),
            "counterfactual": self._score_counterfactual(),
            "transfer": self._score_transfer(),
            "efficiency": self._score_efficiency(),
        }
```

### Randomizer

```python
class Randomizer:
    """Manages multi-level randomization with anti-memorization guarantees."""
    
    def __init__(self, seed: int = None):
        self.rng = np.random.default_rng(seed)
        self._used_configs = set()
    
    def randomize_surface(self, difficulty: float) -> dict:
        """Colors, textures, positions — visual properties."""
        ...
    
    def randomize_structure(self, difficulty: float) -> dict:
        """Number of objects, layout topology, causal graph."""
        ...
    
    def randomize_physics(self, difficulty: float) -> dict:
        """Gravity, friction, mass, elasticity."""
        ...
    
    def randomize_temporal(self, difficulty: float) -> dict:
        """Delays, sequence ordering, speed."""
        ...
    
    def get_config_hash(self, config: dict) -> str:
        """Ensure no duplicate configurations in evaluation."""
        ...
```

## Implementation Priority

### Phase 1: Foundation + L1 (Weeks 1–3)
1. Core framework (`base_env.py`, `randomizer.py`, `difficulty.py`, `scoring.py`)
2. Basic MuJoCo assets (tabletop arena, simple objects, gripper agent)
3. Env 1.1 (Contingency Detection) — simplest environment
4. Env 1.3 (Pavlovian Cue) — classical conditioning baseline
5. Basic test suite

### Phase 2: L2 Environments (Weeks 4–7)
6. Env 2.4 (A-not-B) — critical transition test, mechanically simple
7. Env 2.1 (Trap-Tube) — most literature-backed L2 test
8. Env 2.5 (Blicket Detector) — tests causal structure inference
9. Env 2.3 (Rake Task) — tool use
10. Env 2.2 (Aesop's Fable) — requires fluid simulation (most complex)

### Phase 3: L3 Environments (Weeks 8–11)
11. Env 3.1 (Counterfactual Tool Selection) — simplest L3
12. Env 3.5 (Invisible Displacement) — well-defined protocol
13. Env 3.2 (Outcome Attribution) — causal attribution
14. Env 3.3 (Regret Paths) — counterfactual policy update
15. Env 3.4 (Broken Tool) — counterfactual diagnosis

### Phase 4: Progressive + Evaluation (Weeks 12–14)
16. Env P.1 (Support Progression) — cross-level integration
17. Env P.2 (String-Pulling Progression) — cross-level integration
18. Full evaluation pipeline (CLS, CausalGap, benchmarking)
19. Visualization and reporting tools

## MuJoCo Model Considerations

### Agent Types
- **Gripper agent**: Simple 2-DOF gripper for tabletop tasks (most environments)
- **Humanoid hand**: For tasks requiring dexterous manipulation
- **Full humanoid**: For locomotion + manipulation (progressive tasks)
- **Simplified quadruped**: Optional, for animal-inspired variants

### Physics Fidelity
- **Rigid body**: All environments (MuJoCo default)
- **Soft body**: Optional for rope/string tasks (Env P.2)
- **Fluid**: Simplified for Aesop's Fable (Env 2.2) — use particle-based or height-field approximation
- **Friction model**: Elliptic cone (MuJoCo default) with randomizable coefficients

### Observation Spaces
Each environment provides a multi-modal observation:
```python
observation_space = Dict({
    "rgb": Box(0, 255, (H, W, 3)),         # Camera image
    "depth": Box(0, 10, (H, W)),            # Depth map
    "proprioception": Box(-inf, inf, (D,)),  # Joint states
    "task_phase": Discrete(N),               # Current phase indicator
})
```

### Action Spaces
Standardized per agent type:
```python
# Gripper agent
action_space = Box(-1, 1, (4,))  # x, y, z, grip

# Humanoid hand
action_space = Box(-1, 1, (20,))  # Joint torques

# Discrete selection (for identification tasks)
action_space = Discrete(N)  # Select object/location
```

## Verification Strategy

### Unit Tests
- Each environment has property-based tests verifying:
  - Randomization produces valid configurations
  - Reward function is correct
  - Transfer conditions change the right properties
  - Scoring metrics are bounded [0, 1]

### Integration Tests
- Full episode rollout with scripted optimal policy → max score
- Full episode rollout with random policy → near-zero score
- Transfer condition tests: optimal policy on base → verify behavior on transfer

### Benchmark Validation
- Run random baseline → verify L1 partial success, L2/L3 failure
- Run scripted "causal" baseline → verify full success
- Compare CausalGap between the two → should be 0 for causal, >0 for random
