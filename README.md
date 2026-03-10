# MuJoCo Causal Ladder Test Suite

A systematic battery of embodied environments in MuJoCo designed to evaluate whether robotic agents (humanoid, quadruped, or avian) can ascend **Pearl's Ladder of Causation** — from Level 1 (Association) through Level 2 (Intervention) to Level 3 (Counterfactual reasoning).

Each task is grounded in **real developmental psychology**, **primate cognition**, and **corvid intelligence** literature, and is designed to expose the fundamental limitations of Vision-Language-Action (VLA) models that rely on correlative pattern matching.

## Why This Matters

Current VLA models (RT-2, Octo, OpenVLA, π₀, etc.) are trained on large-scale observation datasets and excel at Level 1 (association). However, they fundamentally lack:

- **Interventional reasoning** — predicting the effect of novel actions on the world
- **Counterfactual reasoning** — imagining "what would have happened if I had acted differently?"

This test suite provides a rigorous, randomizable benchmark to **quantify** where these models fail on the causal ladder.

## Structure

```
mujoco-causality/
├── README.md                          # This file
├── ENVIRONMENT_DESIGN.md              # Full environment specifications
├── environments/
│   ├── level1_association/            # L1: Seeing / Correlating
│   ├── level2_intervention/           # L2: Doing / Intervening  
│   └── level3_counterfactual/         # L3: Imagining / Counterfactual
├── agents/                            # Agent model wrappers
├── evaluation/                        # Scoring & metrics
└── assets/                            # MuJoCo XML models & textures
```

## Quick Reference

| Level | Pearl's Rung | Question | Capability | Species Benchmark |
|-------|-------------|----------|------------|-------------------|
| L1 | Association | "What if I **see**…?" | P(Y\|X) | All animals |
| L2 | Intervention | "What if I **do**…?" | P(Y\|do(X)) | Primates, corvids |
| L3 | Counterfactual | "What if I **had done** differently?" | P(Y_x'\|X=x, Y=y) | Humans (age 6+) |

## License

MIT
