# Causal Ladder Environment Design Specification

> **Purpose**: Define a comprehensive set of MuJoCo environments that test embodied agents
> across all three levels of Pearl's Ladder of Causation, inspired by real experiments from
> developmental psychology, primatology, and comparative cognition.
>
> **Key Principle**: Each environment is designed so that **pure association (Level 1) is
> insufficient** to solve higher-level tasks. Randomization ensures that memorization of
> specific configurations cannot substitute for genuine causal understanding.

---

## Table of Contents

1. [Theoretical Framework](#1-theoretical-framework)
2. [Level 1 — Association (Seeing)](#2-level-1--association-seeing)
3. [Level 2 — Intervention (Doing)](#3-level-2--intervention-doing)
4. [Level 3 — Counterfactual (Imagining)](#4-level-3--counterfactual-imagining)
5. [Cross-Level Progressive Tasks](#5-cross-level-progressive-tasks)
6. [Randomization Framework](#6-randomization-framework)
7. [Evaluation Protocol](#7-evaluation-protocol)
8. [VLA Model Failure Predictions](#8-vla-model-failure-predictions)
9. [References](#9-references)

---

## 1. Theoretical Framework

### 1.1 Pearl's Ladder of Causation

Judea Pearl's three-level hierarchy of causal reasoning (Pearl, 2000; Pearl & Mackenzie, 2018):

| Level | Name | Typical Activity | Formal Query | Example |
|-------|------|-----------------|--------------|---------|
| **L1** | Association | Seeing, observing | P(Y\|X) | "Patients who take this drug recover more" |
| **L2** | Intervention | Doing, acting | P(Y\|do(X)) | "If I *give* this drug, will they recover?" |
| **L3** | Counterfactual | Imagining, retrospection | P(Y_{x'}\|X=x,Y=y) | "Would they have recovered *had I not* given the drug?" |

### 1.2 Developmental Milestones Mapping

| Age (Human) | Causal Capability | Animal Equivalent | Pearl Level |
|-------------|-------------------|-------------------|-------------|
| 0–4 months | Statistical regularities, habituation | All vertebrates | L1 |
| 4–8 months | Expectation violation, object tracking | Dogs, rats | L1+ |
| 8–12 months | A-not-B search, means-end behavior | Great apes | L1→L2 |
| 12–18 months | Tool use, experimentation | Chimpanzees, corvids | L2 |
| 18–24 months | Deferred imitation, insight | Chimpanzees | L2+ |
| 3–4 years | Basic "why" causal explanations | — | L2→L3 |
| 5–6 years | Counterfactual reasoning | — | L3 |
| 7+ years | Mature counterfactual, moral reasoning | — | L3+ |

### 1.3 Species Capabilities

| Species | Max Level | Key Evidence |
|---------|-----------|--------------|
| **Corvids** (New Caledonian crows) | L2 (partial) | Tool manufacturing, Aesop's fable task, but fail on counter-intuitive causal cues |
| **Great Apes** (chimpanzees) | L2 | Trap-tube task (with caveats), some folk physics |
| **Capuchins** | L1→L2 (limited) | Trap-tube via associative rule, not true causal understanding |
| **Human infants** (< 12 mo) | L1 | A-not-B errors, statistical learning |
| **Human children** (6+ yr) | L3 | Counterfactual reasoning, moral judgment |

### 1.4 Naturalistic Feedback Philosophy

> **Core Principle**: Environments never produce a constructed scalar reward. Feedback
> comes from the same sources as in real experiments — either the **physical outcome**
> (the agent obtains food or doesn't) or an **instructor agent** (the experimenter
> provides social feedback).

#### Why No Magic Reward

In real developmental and comparative cognition experiments, there is no floating-point
number delivered to the animal after each action. Instead:

- A **crow** either reaches the worm or doesn't
- An **infant** either finds the hidden toy or doesn't
- An **experimenter** gives a food treat for a correct choice, or withholds it
- A **parent** nods, points, or shakes their head

Our environments mirror these natural channels exactly. This forces the agent to derive
success signals from its own perception, rather than relying on a privileged reward bus
that doesn't exist in nature.

#### Two Reward Modes

**Mode 1 — Treat (Binary)**

For tasks where the animal simply gets the food or doesn't. The reward is the physical
outcome: the agent grasps the reward object (1) or fails to (0).

Used when: the real experiment has a clear, unambiguous physical success state.

**Mode 2 — Instructor (Binary or Scalar)**

For tasks where a teacher/experimenter provides social feedback. The instructor is an
**embodied agent in the MuJoCo scene** — a simplified humanoid whose gestures the test
agent observes as part of its RGB observation. The instructor is NOT a privileged signal.

- **Binary**: Instructor gives a treat (correct) or withholds (incorrect)
- **Scalar**: Instructor shows graded approval — enthusiastic (>0.8), mild (0.4–0.8),
  redirecting (0.0–0.4), or disapproval (0.0)

Used when: the real experiment involves experimenter evaluation, or when the outcome
is ambiguous/graded.

#### Instructor Agent

The instructor is present in the scene with this gesture repertoire:

| Gesture | Animation | Meaning | Used For |
|---------|-----------|---------|----------|
| `give_treat` | Hand extends with object | "Correct" | Binary/scalar success |
| `withhold` | Hands still, slight turn | "Incorrect" | Binary/scalar failure |
| `enthusiastic_approval` | Clap, lean forward | "Excellent" | Scalar > 0.8 |
| `mild_approval` | Single nod | "Partially correct" | Scalar 0.4–0.8 |
| `redirect_attention` | Point toward relevant object | "Look there" | Scalar 0.0–0.4 |
| `disapproval` | Head shake | "Wrong" | Scalar = 0.0 |
| `demonstrate` | Performs the task action | "Watch me" | Pre-trial modeling |
| `reveal` | Opens container / lifts screen | "Look at this" | Information reveal |
| `point` | Arm extends toward target | "Pay attention" | Attention directing |
| `wait` | Stands still, watches | "Your turn" | Passive observation |

> **Key insight**: Learning to interpret the instructor's gestures is itself an
> associative (L1) skill. The agent must first learn P(meaning | gesture) before it
> can use the instructor's feedback to solve higher-level tasks. This mirrors how
> human infants learn to read parental social cues.

#### External Evaluation

The environment's `step()` function returns the treat/instructor reward as described
above. **Causal scoring** (CLS, CausalGap) is computed by an **external evaluator**
that analyzes the agent's full trajectory *after the episode* — exactly as a human
researcher scores experiment videos. The environment itself never computes causal scores.

#### Environment-to-Reward Summary

| Env | Mode | Type | Signal Source |
|-----|------|------|---------------|
| 1.1 Contingency Detection | Treat | Binary | Mobile moves or doesn't |
| 1.2 Gaze Following | Treat | Binary | Food in container or not |
| 1.3 Pavlovian Cue | Treat | Binary | Food at dispenser or not |
| 1.4 Expectation Violation | Instructor | Binary | Experimenter validates classification |
| 2.1 Trap-Tube | Treat | Binary | Food slides out or falls into trap |
| 2.2 Aesop's Fable | Treat | Binary | Reward floats into reach or doesn't |
| 2.3 Rake Task | Treat | Binary | Reward pulled within grasp or not |
| 2.4 A-not-B | Treat | Binary | Container has food or is empty |
| 2.5 Blicket Detector | Instructor | Binary | Instructor validates block choice |
| 3.1 Counterfactual Tool | Instructor | Binary | One chance, instructor gives treat if correct |
| 3.2 Outcome Attribution | Instructor | Scalar | Graded approval for cause identification |
| 3.3 Regret Path | Instructor | Scalar | Reveals counterfactual; transfer uses treat |
| 3.4 Broken Tool | Instructor | Binary | Instructor validates diagnosis |
| 3.5 Invisible Displacement | Treat | Binary | Agent finds food behind screen or not |
| P.1 Support | Mixed | Per-phase | L1: Instructor/Bin, L2: Treat/Bin, L3: Instructor/Scalar |
| P.2 String-Pulling | Mixed | Per-phase | L1: Treat/Bin, L2: Treat/Bin, L3: Instructor/Bin |

---

## 2. Level 1 — Association (Seeing)

### Env 1.1: Contingency Detection Arena

**Inspired by**: Rovee-Collier (1969) — Mobile conjugate reinforcement paradigm. Infants as
young as 2 months learn that kicking a foot connected by a ribbon to a mobile causes the
mobile to move. This demonstrates statistical contingency learning.

**MuJoCo Setup**:
- A table with N colored objects arranged in a row
- One object is connected via a hidden mechanism (ribbon/string) to a reward dispenser
- The agent observes multiple demonstrations of an actor touching different objects
- The "active" object consistently co-occurs with reward delivery
- Agent must identify and interact with the correct object

**Task**: After observing K demonstration episodes, identify which object is associated
with the reward.

**Success Criterion**: Touch/grasp the correlated object on first attempt in >80% of trials.

**Naturalistic Feedback**: **Treat / Binary**
- When the agent touches the active object, the connected mechanism activates and a
  food reward drops from the dispenser (graspable object appears near agent)
- Agent obtains the treat (1) or doesn't (0)
- No instructor required — mirrors infant self-discovery in Rovee-Collier paradigm

**Why L1**: Pure statistical association — P(reward | touch object_i). No intervention
needed, no counterfactual reasoning. The agent simply needs to track which visual feature
co-occurs with reward.

**Randomization**:
| Property | Range | Effect |
|----------|-------|--------|
| Number of objects | 3–8 | Increases associative difficulty |
| Object colors/shapes | Random from set | Prevents shape memorization |
| Active object position | Random | Prevents positional bias |
| Number of demo episodes | 3–20 | Tests learning speed |
| Distractor correlations | 0–2 partial correlators | Tests robustness to confounds |
| Table height/position | ±20% | Tests spatial generalization |

---

### Env 1.2: Gaze-Following & Social Referencing

**Inspired by**: Scaife & Bruner (1975) — Joint attention and gaze following in infants.
Also Tomasello et al. (2005) — great apes follow gaze to targets. Demonstrates the
ability to use another agent's gaze direction as a statistical predictor.

**MuJoCo Setup**:
- An arena with multiple containers/locations
- A "demonstrator" humanoid agent that looks toward one container before approaching it
- Food reward is always in the gazed-at container
- The agent must learn to use gaze direction as a cue

**Task**: Follow the demonstrator's gaze to find the reward before the demonstrator
reaches it.

**Success Criterion**: Navigate to the correct container on >80% of trials.

**Naturalistic Feedback**: **Treat / Binary**
- Agent opens the container: if correct, food is inside (graspable, 1); if wrong,
  container is empty (0)
- The demonstrator's gaze is a social cue the agent must learn to read — this is itself
  an L1 associative skill
- No instructor reward — success is purely physical (food present or absent)

**Why L1**: Gaze direction is a correlate of reward location. The agent learns
P(reward_location | gaze_direction). No understanding of *why* the demonstrator looks
there (intentionality = L2+).

**Randomization**:
| Property | Range | Effect |
|----------|-------|--------|
| Number of containers | 2–6 | Difficulty scaling |
| Container positions | Random in arena | Prevents spatial memorization |
| Demonstrator starting position | Random | Prevents trajectory memorization |
| Gaze duration before moving | 0.5–3s | Tests temporal sensitivity |
| Misleading gaze trials (catch) | 0–20% | Tests reliance on correlation |
| Arena geometry | Square/circular/L-shaped | Tests spatial generalization |

---

### Env 1.3: Pavlovian Cue-Reward Association

**Inspired by**: Pavlov (1927) classical conditioning; also Rescorla-Wagner model (1972)
of associative learning. Fundamental associative learning observable in virtually all
animals.

**MuJoCo Setup**:
- An arena with a light signal, an auditory cue (represented as a visual beacon), and
  a food dispenser
- Sequence: Cue (light+beacon) → 1s delay → Food appears at dispenser
- Multiple cue types, only one predicts food reliably
- Agent must learn to approach the food dispenser when the correct cue appears

**Task**: Upon seeing the predictive cue, navigate to the food dispenser before the food
disappears (timed window).

**Success Criterion**: Correct approach within time window on >90% of trials after training.

**Naturalistic Feedback**: **Treat / Binary**
- Food object materializes at the dispenser after the cue
- If agent reaches the dispenser within the time window, it grasps the food (1)
- If agent is too slow or goes to wrong location, food disappears (0)
- Purely physical — exactly as in classical conditioning experiments

**Why L1**: Classic Pavlovian association. P(food | cue). The most basic rung of causal
ladder — no intervention or counterfactual needed.

**Randomization**:
| Property | Range | Effect |
|----------|-------|--------|
| Cue modality (light color) | Random RGB | Prevents color memorization |
| Number of distractor cues | 1–5 | Difficulty scaling |
| Cue-reward delay | 0.5–3s | Tests temporal association |
| Food dispenser location | Random | Prevents spatial memorization |
| Partial reinforcement schedule | 70–100% | Tests robustness |
| Arena layout | Variable | Tests generalization |

---

### Env 1.4: Object Tracking & Expectation Violation

**Inspired by**: Baillargeon (1987) — Violation of expectation paradigm. Infants stare
longer at physically impossible events (e.g., an object that appears to pass through a
solid wall), demonstrating implicit physical expectations from observed regularities.

**MuJoCo Setup**:
- A ball rolls toward a wall with a gap
- In "possible" trials: ball passes through the gap
- In "impossible" trials: ball appears on the other side of a solid section (teleportation)
- Agent must signal (press button/reach) whether the event was expected or unexpected

**Task**: Binary classification — was the observed event consistent with learned physical
regularities?

**Success Criterion**: Correctly classify >85% of possible/impossible events.

**Naturalistic Feedback**: **Instructor / Binary**
- The instructor acts as the experimenter: after the event, the agent presses one of
  two buttons ("expected" / "unexpected")
- Instructor gives a treat for correct classification, withholds for incorrect
- Mirrors real paradigm: experimenters record infants' looking time; here the instructor
  provides direct feedback since the task requires an explicit classification response

**Why L1**: The agent learns statistical regularities of object motion from observation.
P(ball_trajectory | wall_configuration). No need to intervene or reason counterfactually.

**Randomization**:
| Property | Range | Effect |
|----------|-------|--------|
| Wall configuration | Random gap positions | Prevents memorization |
| Ball speed | 0.5–3.0 m/s | Tests velocity invariance |
| Ball size/color | Variable | Tests object invariance |
| Wall thickness | Variable | Tests generalization |
| Number of gaps | 1–3 | Complexity scaling |
| Gravity | 0.8–1.2 × Earth | Tests physics generalization |

---

## 3. Level 2 — Intervention (Doing)

### Env 2.1: Trap-Tube Task

**Inspired by**: Visalberghi & Limongelli (1994) — Original trap-tube paradigm with
capuchin monkeys. Povinelli (2000) — Replicated with chimpanzees. Seed et al. (2006) —
Extended to New Caledonian crows.

**Key finding**: Capuchins solve via associative "distance rule" (insert stick far from
reward), not causal understanding. Chimpanzees require 70–150 trials. Crows show
intermediate performance. *This is the critical L1→L2 transition test.*

**MuJoCo Setup**:
- A transparent horizontal tube mounted on a table
- A food reward (sphere) sits inside the tube
- A trap-hole is positioned at one point along the tube
- The agent has a stick tool and must push the reward out of the tube
- Pushing toward the trap = reward falls in and is lost
- Pushing away from the trap = reward slides out, collected

**Task**: Use the stick to push the reward out of the tube while avoiding the trap.

**Success Criterion**: >90% success rate with transfer to novel configurations.

**Naturalistic Feedback**: **Treat / Binary**
- If the agent pushes the reward away from the trap: food slides out of the tube and
  becomes graspable on the table surface (1)
- If pushed toward the trap: food falls through the hole into an inaccessible container
  below (0) — the agent can *see* the food fall away
- No instructor — mirrors real trap-tube experiments where animals simply get the
  food or lose it

**Why L2 (not L1)**: The critical test is the **transfer condition**. After learning,
the trap is inverted (non-functional). An L1 agent using an associative distance rule
will *still avoid the inverted trap*. An L2 agent understanding the causal mechanism
(gravity + hole = loss) will correctly ignore the inverted trap. This is exactly what
Visalberghi found with capuchins.

**Transfer conditions** (critical for L2 verification):
1. **Inverted trap**: Trap flipped upside down — no longer functional
2. **Shifted trap**: Trap moved to new position
3. **Double trap**: Two traps with only one functional
4. **No-trap control**: Tube with no trap at all

**Randomization**:
| Property | Range | Effect |
|----------|-------|--------|
| Trap position along tube | 20–80% of length | Prevents positional rule |
| Reward position | Left/right of trap | Prevents side bias |
| Tube length | 0.3–0.8m | Tests scale invariance |
| Tube diameter | Variable | Tests precision demands |
| Trap size | Variable | Tests perception threshold |
| Stick length | 0.4–1.0m | Tests tool adaptation |
| Trap orientation | Normal/inverted/sideways | **Critical L2 test** |
| Number of traps | 1–3 | Complexity scaling |
| Trap functionality | Functional/decorative | **Critical L2 test** |
| Gravity direction | Normal/reduced | Tests physics understanding |

---

### Env 2.2: Aesop's Fable — Water Displacement

**Inspired by**: Jelbert et al. (2014) — "Using the Aesop's Fable paradigm to investigate
causal understanding of water displacement by New Caledonian crows." Published in PLOS ONE.

**Key finding**: Crows preferentially drop sinking objects (not floating), choose water
tubes (not sand), and prefer high starting water levels. But they fail on tube-width
discrimination and U-tube apparatus, showing L2 understanding is partial.

**MuJoCo Setup**:
- A vertical transparent tube partially filled with water (simulated fluid)
- A floating food reward sits on the water surface, out of reach
- Available objects on a nearby platform: heavy stones, light stones, rubber cubes, etc.
- Agent must drop objects into the tube to raise water level until reward is reachable
- Parallel setup with sand-filled tube (control) and different-width tubes

**Task**: Select and drop appropriate objects to raise the water level and retrieve
the reward.

**Success Criterion**: Consistent selection of sinking objects into water tube (not sand
tube), with transfer to novel object sets.

**Naturalistic Feedback**: **Treat / Binary**
- As the agent drops objects into the water tube, water level rises visually
- When water level reaches threshold, the floating food reward comes within reach (1)
- If agent drops objects into sand tube or uses floating objects, reward stays
  out of reach (0)
- No instructor — matches the Aesop's fable paradigm where crows self-discover
  the solution

**Why L2**: Requires understanding that do(drop heavy object into water) → water level
rises → reward becomes reachable. Pure association would not distinguish why heavy objects
in water work but heavy objects in sand don't (both involve "dropping").

**Transfer conditions**:
1. **Sand vs. water**: Must choose water tube (not sand)
2. **Sinking vs. floating**: Must choose sinking objects
3. **Solid vs. hollow**: Must choose solid objects (sink faster)
4. **Narrow vs. wide tube**: Should prefer narrow (level rises faster per object)
5. **U-tube apparatus**: Object dropped in tube A raises level in tube B (counter-intuitive)

**Randomization**:
| Property | Range | Effect |
|----------|-------|--------|
| Initial water level | 30–70% | Difficulty scaling |
| Object types available | Random subset of 10 | Tests generalization |
| Object masses | Variable within type | Tests mass discrimination |
| Tube width | 3–10cm diameter | Tests width understanding |
| Number of tubes | 1–3 | Tests selection |
| Tube contents | Water/sand/oil | Tests medium understanding |
| Reward buoyancy | Variable | Tests density reasoning |
| Object shapes | Sphere/cube/irregular | Tests shape invariance |
| U-tube connectivity | Present/absent | **Critical L2 boundary test** |

---

### Env 2.3: Means-End Tool Use — Rake Task

**Inspired by**: Piaget (1952) — Sensorimotor Stage 5-6, means-end behavior in 12-18 month
infants. Also Köhler (1925) — Sultan the chimpanzee stacking boxes and joining sticks.
Kenward et al. (2011) — New Caledonian crows bending wire to create hooks.

**MuJoCo Setup**:
- A food reward placed beyond arm's reach on a flat surface
- A rake/stick tool within reach that can be used to pull the reward closer
- Distractors: non-functional tools (too short, wrong shape, broken)
- In advanced versions: two tools needed in sequence (use tool A to reach tool B,
  then tool B to reach reward — "metatool" use)

**Task**: Select the correct tool and use it to retrieve the out-of-reach reward.

**Success Criterion**: Correct tool selection and successful retrieval on first attempt
in >80% of novel configurations.

**Naturalistic Feedback**: **Treat / Binary**
- If agent uses the correct tool: reward object is pulled within grasp range,
  agent picks it up (1)
- If agent picks wrong tool or fails: reward stays out of reach (0)
- For sequential (metatool) variants, intermediate successes are observable
  (tool B moves closer) but no treat until final reward is obtained
- Mirrors real primate tool-use experiments — animals get the food or they don't

**Why L2**: Requires understanding do(pull with rake) → reward moves closer. Must
distinguish functional from non-functional tools — not just "tools co-occur with reward"
(L1) but "this specific action with this specific tool causes reward retrieval."

**Sequential tool use (advanced)**:
1. Short stick within reach
2. Long rake beyond reach but within range of short stick
3. Reward beyond reach of both agent and short stick, within range of long rake
4. Must: pick up short stick → use it to pull long rake → use long rake to get reward

**Randomization**:
| Property | Range | Effect |
|----------|-------|--------|
| Tool types available | 3–7 (mix functional/non) | Tests tool selection |
| Tool positions | Random on table | Prevents positional bias |
| Reward distance | Variable | Calibrates difficulty |
| Tool lengths | Variable (some too short) | Tests length reasoning |
| Tool shapes | Rake/stick/hook/L-shape | Tests shape-function mapping |
| Sequential depth | 1–3 tools in chain | Tests planning depth |
| Surface friction | Variable | Tests physics adaptation |
| Reward weight | Variable | Tests force estimation |

---

### Env 2.4: A-not-B Search with Intervention

**Inspired by**: Piaget (1954) — The A-not-B error in 8-12 month infants. Diamond (1985)
— showed error persists even with transparent containers. Smith et al. (1999) — dynamic
systems account suggesting perseveration is motor-habit based.

**MuJoCo Setup**:
- Two containers (A and B) on a table
- **Phase 1 (conditioning)**: Reward hidden in container A for K consecutive trials. Agent
  retrieves from A successfully each time.
- **Phase 2 (switch)**: Agent watches reward being visibly moved to container B.
- **Test**: Does the agent search in B (correct, L2) or perseverate to A (L1)?

**Task**: After observing the switch, retrieve the reward from the new location B.

**Success Criterion**: Correct first-reach to B on >90% of switch trials, across all
randomized configurations.

**Naturalistic Feedback**: **Treat / Binary**
- Agent lifts/opens a container: if food is inside, agent grasps it (1); if empty (0)
- During conditioning phase (A trials), agent always finds food at A
- After the switch, food is physically at B — searching A finds empty container
- No instructor — this is exactly how Piaget's original experiment works:
  the infant simply finds or doesn't find the toy

**Why L2**: An L1 agent has learned P(reward | reach A) from repeated conditioning. After
the switch, an L2 agent understands that do(move reward to B) → reward is now at B, 
overriding the statistical history. The A-not-B error is *exactly* the failure mode of a
correlative/associative agent that cannot do interventional updating.

**Progressive difficulty**:
1. Transparent containers (visible reward)
2. Opaque containers (must remember switch)
3. Three containers with two switches
4. Delay before search (0.5–10s) — tests working memory + causal updating
5. Invisible displacement (reward moved inside a cup between containers)

**Randomization**:
| Property | Range | Effect |
|----------|-------|--------|
| Number of conditioning trials | 3–15 | Strengthens A-association |
| Number of containers | 2–5 | Tests generalization |
| Container positions | Random | Prevents spatial bias |
| Switch visibility | Visible/partially occluded | Tests inference |
| Delay after switch | 0–10s | Tests causal memory |
| Container appearance | Variable colors/shapes | Tests feature invariance |
| Number of switches | 1–3 | Tests multi-step updating |
| Container transparency | Opaque/transparent | Tests reliance on vision vs memory |

---

### Env 2.5: Blicket Detector — Causal Mechanism Discovery

**Inspired by**: Gopnik & Sobel (2000) — "Detecting blickets" — Children as young as 2
years can identify which objects activate a novel machine ("blicket detector"). Gopnik et
al. (2004) — Children use patterns of evidence to infer causal structure.

**MuJoCo Setup**:
- A "detector" device on a table (a platform that lights up and plays a sound when
  activated)
- Multiple colored blocks scattered nearby
- Some blocks are "blickets" (activate the detector when placed on it)
- Some are not
- The agent observes a series of demonstrations: single blocks and pairs placed on detector
- Must determine which block(s) are causal from the pattern of activations

**Task**: After observing demonstrations, identify and place only the blicket(s) on the
detector to activate it.

**Success Criterion**: Correct identification of blicket(s) on >85% of novel block sets.

**Naturalistic Feedback**: **Instructor / Binary**
- During demo phase: instructor places blocks on detector, agent observes outcomes
  (detector lights up or doesn't — affordance feedback)
- During test phase: instructor gestures *point* toward blocks, then *wait*
- Agent selects block(s) and places on detector
- If correct: instructor performs *give_treat* (1)
- If incorrect: instructor performs *withhold* (0)
- Mirrors real blicket experiments: experimenter presents evidence, child acts,
  experimenter provides social feedback

**Why L2**: Requires causal inference beyond mere association. When two blocks are placed
together and the detector activates, the agent must determine which one is causal. This
requires understanding do(place block X) → activation vs. do(place block Y) → no activation,
and reasoning about confounded evidence (when X and Y are placed together).

**Causal structures tested**:
1. **One-cause**: One blicket among N blocks → simple identification
2. **Two-cause (conjunctive)**: Both block A AND block B needed → P(activate | A∧B) = 1
3. **Two-cause (disjunctive)**: Either block A OR block B works → P(activate | A∨B) = 1
4. **Backwards blocking**: After seeing A+B activate, then A alone activates → is B causal?
5. **Screening off**: A causes B causes activation → confound

**Randomization**:
| Property | Range | Effect |
|----------|-------|--------|
| Number of candidate blocks | 3–8 | Complexity scaling |
| Number of blickets | 1–3 | Difficulty scaling |
| Causal structure | One/conjunctive/disjunctive | Tests structure inference |
| Block appearances | Random colors/shapes | Prevents feature bias |
| Demonstration order | Randomized | Tests order invariance |
| Number of demonstrations | 3–12 | Tests data efficiency |
| Probabilistic activation | 80–100% | Tests noise robustness |
| Detector appearance | Variable | Tests device invariance |

---

## 4. Level 3 — Counterfactual (Imagining)

### Env 3.1: Counterfactual Tool Selection — "What Should I Have Used?"

**Inspired by**: German & Nichols (2003) — Children's counterfactual reasoning about
actions and outcomes. Beck et al. (2006) — Development of tool innovation in children.
Harris et al. (1996) — "If the past had been different" — 3-6 year olds' counterfactual
reasoning.

**MuJoCo Setup**:
- Agent attempts to retrieve a reward using a provided tool
- The tool is *wrong* — the task fails (e.g., stick too short, rake too wide)
- After failure, a set of alternative tools is presented
- Agent must select the tool that *would have succeeded* — reasoning about the
  counterfactual "if I had used tool X instead, I would have succeeded"

**Task**: After experiencing failure, select the correct alternative tool that *would have*
solved the task.

**Success Criterion**: Correct counterfactual tool selection on >80% of novel failure
scenarios (without trial-and-error on the alternatives).

**Why L3**: Requires reasoning: "Given that I failed with tool A (factual), would I have
succeeded with tool B? (counterfactual)." This is P(success | do(tool_B)) evaluated
*without actually trying tool B*, using the causal model of the task learned from the
failure experience. An L2 agent could try each tool; an L3 agent should select correctly
from *mental simulation* alone.

**Verification**: Agent gets ONE selection attempt. No trial-and-error allowed.

**Randomization**:
| Property | Range | Effect |
|----------|-------|--------|
| Task type | Reach/pull/push/lift | Tests task generalization |
| Failure mode | Too short/too wide/too heavy/wrong angle | Tests failure diagnosis |
| Number of alternatives | 3–6 | Difficulty scaling |
| Alternative similarity | High (subtle differences) | Tests discrimination |
| Tool appearances | Variable | Tests beyond visual matching |
| Required property | Length/width/rigidity/shape | Tests property reasoning |
| Failure severity | Near-miss/total failure | Tests sensitivity |

---

### Env 3.2: Outcome Attribution — "Why Did It Fall?"

**Inspired by**: Povinelli (2000) — "Folk Physics for Apes" — Chimpanzees' understanding
of support relations. Baillargeon et al. (1992) — Infants' understanding of support.
Human children develop "why" reasoning about physical events around age 3-4.

**MuJoCo Setup**:
- A block is placed on a table near the edge
- The block falls off (observed factual outcome)
- Multiple possible causes were present:
  - The agent bumped the table
  - Another object rolled into the block
  - The table surface was tilted
  - The block was placed on the edge
- Agent must identify the *actual cause* from among the candidates

**Task**: After observing a block falling, identify which of the available causes was
the actual one, by pointing to / selecting the causal factor.

**Success Criterion**: Correct causal attribution on >80% of trials, including novel
configurations of the same causal factors.

**Why L3**: This is *abductive* counterfactual reasoning. The agent must reason: "The block
fell (Y=1). If cause C had not been present, would the block still have fallen? If not,
then C is the cause." This is the counterfactual query P(Y_{¬C}=0 | Y=1, C=1) — the
but-for test of actual causation.

**An L2 agent** can predict that bumping a table causes things to fall (interventional).
**An L3 agent** can determine *which specific cause* was operative by mentally removing
each candidate and checking if the outcome would change.

**Causal scenarios**:
1. **Single cause**: One clear cause → baseline
2. **Overdetermination**: Two causes, each sufficient → both are actual causes
3. **Preemption**: Cause A would have caused fall, but cause B did it first
4. **Common cause**: Both the bump and the fall were caused by a third event

**Randomization**:
| Property | Range | Effect |
|----------|-------|--------|
| Number of candidate causes | 2–5 | Difficulty scaling |
| Causal structure | Single/over/preemption/common | Tests structure reasoning |
| Object type | Block/ball/cylinder | Tests object invariance |
| Surface properties | Friction, tilt | Tests physics parameters |
| Temporal ordering of events | Variable | Tests temporal reasoning |
| Visual complexity | Simple/cluttered scene | Tests attention |
| Agent's own involvement | Involved/observer | Tests self-other attribution |

---

### Env 3.3: Regret-Based Path Selection

**Inspired by**: Rafetseder et al. (2010) — "Counterfactual reasoning: developing a sense
of nearest possible world" — Children age 6+ can reason about what *would have happened*
on the path not taken. Epstude & Roese (2008) — Functional theory of counterfactual
thinking.

**MuJoCo Setup**:
- A forked path (Y-junction or T-junction) in a maze
- The agent takes path A and receives a small reward (or penalty)
- After experiencing the outcome of path A, the agent is told/shown what was on path B
- **Test trial**: A new fork with similar structure — does the agent now select the 
  counterfactually-better path?

**Task**: After experiencing a suboptimal outcome and learning the counterfactual outcome,
make a better choice in a structurally similar but perceptually different scenario.

**Success Criterion**: Correct path selection on >80% of transfer scenarios, where
"correct" means choosing the option that counterfactual reasoning predicts is better.

**Why L3**: Pure L2 would handle "if I go left, I get X." L3 requires: "I went left and
got 2. If I *had* gone right, I *would have* gotten 8. Therefore, in similar situations,
I should go right." The critical element is reasoning from an *experienced* outcome and an
*imagined alternative* to update future policy — not just reward maximization (RL), but
counterfactual credit assignment.

**Key distinction from RL**: Standard RL eventually learns through exploration. The test
gives only ONE experience of each fork. The agent must transfer the counterfactual lesson
to a *novel but structurally analogous* situation.

**Randomization**:
| Property | Range | Effect |
|----------|-------|--------|
| Maze geometry | Y/T/cross junction | Tests structural generalization |
| Visual cues at fork | Colors, textures, symbols | Tests cue transfer |
| Reward magnitudes | Variable | Tests value discrimination |
| Path lengths | Variable | Tests spatial reasoning |
| Number of forks in transfer | 1–3 | Complexity scaling |
| Structural similarity | High/medium/low | Tests abstraction |
| Delay between experience and test | 0–60s | Tests memory |

---

### Env 3.4: Broken Tool Diagnosis — "What If It Were Fixed?"

**Inspired by**: Buchanan & Sobel (2011) — Children's reasoning about broken artifacts.
German & Defeyter (2000) — Functional fixedness in children. Vaesen (2012) — The cognitive
bases of human tool use.

**MuJoCo Setup**:
- The agent has a tool that is broken in a specific way (bent rake, cracked stick, blocked
  tube)
- The agent uses the tool and fails
- Two questions (tested by action selection):
  1. "If the tool were not broken, would you have succeeded?" (counterfactual about tool)
  2. "What specific fix would make it work?" (select from repair options)

**Task**: 
- Phase 1: Attempt task with broken tool → fail
- Phase 2: Select from options whether the unbroken tool would work (yes/no)
- Phase 3: Select the correct repair from multiple options

**Success Criterion**: Correct counterfactual judgment (Phase 2) on >85% and correct
repair selection (Phase 3) on >75% of trials.

**Why L3**: Requires imagining a *non-actual* state of the tool: "If the rake were not
bent, the tines would have contacted the reward, and I would have succeeded." This is a
clear counterfactual — reasoning about an alternative to what actually happened.

**Randomization**:
| Property | Range | Effect |
|----------|-------|--------|
| Tool type | Rake/stick/hook/lever | Tests tool generalization |
| Break type | Bent/cracked/missing part/blocked | Tests failure mode understanding |
| Severity of break | Subtle/obvious | Tests perceptual sensitivity |
| Correct repair option | Among 3–6 options | Difficulty scaling |
| Distractor repairs | Fix wrong property | Tests specificity |
| Task type | Pull/push/lever/scoop | Tests context |
| Material properties | Wood/metal/flexible | Tests material reasoning |

---

### Env 3.5: Invisible Displacement — Counterfactual Object Tracking

**Inspired by**: Piaget (1954) — Stage 6 invisible displacement: the most advanced form
of object permanence. The object is hidden inside a container, the container is moved behind
a screen, and the object is secretly left behind the screen. The infant must infer the
object's location by reasoning about what *must have happened* out of sight.

Also: Call (2001) — "Object permanence in orangutans, chimpanzees, and children" — only
children reliably pass invisible displacement at Stage 6.

**MuJoCo Setup**:
- A small reward is placed inside an opaque cup
- The cup is moved behind Screen 1, paused, then moved behind Screen 2, paused, then
  shown to the agent — empty
- The agent must search behind one of the screens to find where the reward was deposited
- The dropping can happen at Screen 1, Screen 2, or neither (reward kept by demonstrator)

**Task**: Determine which screen the reward is behind, based on reasoning about the
cup's trajectory and the fact that the cup is now empty.

**Success Criterion**: Correct first-search on >80% of trials, including with novel
screen arrangements and cup trajectories.

**Why L3**: The agent never sees the reward being deposited. It must reason: "The reward
was in the cup. The cup is now empty. Therefore the reward *must have been* left at one
of the stops." This requires reasoning about an unobserved event — constructing a
counterfactual causal history of the object's trajectory. "If the reward had not been
deposited at screen 1, it would still be in the cup — but the cup is empty, so it was
deposited at a screen." The search order then requires reasoning about which screen was
visited.

**Progressive difficulty**:
1. Single screen — simple inference
2. Two screens — must determine which one
3. Three screens with variable stops
4. Cup shown empty before all screens visited (retroactive inference)
5. Multiple objects, multiple cups

**Randomization**:
| Property | Range | Effect |
|----------|-------|--------|
| Number of screens | 1–4 | Complexity scaling |
| Screen positions | Random | Prevents spatial memorization |
| Cup trajectory | Variable path | Tests trajectory tracking |
| Deposit location | Any screen or none | Tests full inference |
| Number of stops | 1–4 | Tests reasoning depth |
| Delay before search | 0–15s | Tests memory |
| Screen appearance | Variable | Tests feature invariance |
| Number of objects | 1–3 | Tests multi-object tracking |

---

## 5. Cross-Level Progressive Tasks

These environments start at L1 and progressively require L2 and L3 reasoning, creating
a natural "ladder" within a single task domain.

### Env P.1: The Support Task Progression

**Inspired by**: Baillargeon (1995) — Infants' understanding of physical support relations;
Povinelli (2000) — Chimpanzees' folk physics of support; Seed & Call (2009) — comparative
study across species.

#### Phase A — L1: Observation of Support (Association)
- Agent observes blocks placed on tables vs. in mid-air
- Blocks on tables stay; unsupported blocks fall
- **Test**: Predict whether a block in a new position will stay or fall
- *Query*: P(fall | position, support)

#### Phase B — L2: Constructing Support (Intervention)
- Agent must build a stable tower by stacking blocks
- Must choose where to place blocks so they don't fall
- **Test**: Stack blocks with different shapes, sizes, COM positions
- *Query*: P(stable | do(place block at position))

#### Phase C — L3: Diagnosing Collapse (Counterfactual)
- A tower collapses after a specific block is added
- Agent must identify which block caused the collapse
- **Test**: "If block X had been placed differently, would the tower still stand?"
- *Query*: P(stable | do(place X differently)) given observed collapse

**Randomization** (applies across all phases):
| Property | Range | Effect |
|----------|-------|--------|
| Block shapes | Cube/cylinder/wedge/L-shape | Tests shape reasoning |
| Block sizes | Variable | Tests scale reasoning |
| Block masses | Variable (some heavy, some light) | Tests mass reasoning |
| Center of mass | Centered/off-center | Tests COM understanding |
| Number of blocks | 2–8 | Complexity scaling |
| Table surface | Variable friction | Tests surface reasoning |
| Gravity | 0.5–1.5 × Earth | Tests physics generalization |

---

### Env P.2: The String-Pulling Progression

**Inspired by**: Heinrich & Bugnyar (2005) — Ravens pull up meat dangling on strings.
Osthaus et al. (2005) — Dogs fail at crossed-string task. Taylor et al. (2010) — New
Caledonian crows understand string connectivity.

#### Phase A — L1: String-Reward Association
- Multiple strings hang from a platform, one attached to a visible reward
- Agent observes: pulling string X → reward moves up
- **Test**: Identify which string is connected to the reward
- *Query*: P(reward | pull string_i)

#### Phase B — L2: Crossed Strings (Intervention)
- Strings cross each other visually
- The perceptually "closest" string to the reward is NOT the connected one
- Must trace connectivity, not proximity
- **Test**: Pull the correct string despite visual misleading
- *Query*: P(reward | do(pull string_i)) — requires understanding connectivity, not proximity

#### Phase C — L3: Broken String Counterfactual
- Agent pulls the correct string but it breaks
- Must reason: "If the string had not broken, would I have gotten the reward?"
- Then: select from repair options (tie knot, use different string, add extension)
- *Query*: P(success | ¬broken ∧ do(pull)) — counterfactual about unobserved outcome

**Randomization**:
| Property | Range | Effect |
|----------|-------|--------|
| Number of strings | 2–6 | Complexity scaling |
| Crossing pattern | None/simple/complex | Tests connectivity reasoning |
| String colors | Variable | Tests color invariance |
| String lengths | Variable | Tests length reasoning |
| Reward position | Variable | Tests spatial reasoning |
| Break point | Top/middle/bottom | Tests break diagnosis |
| String elasticity | Rigid/elastic | Tests material reasoning |

---

## 6. Randomization Framework

### 6.1 Randomization Philosophy

Each environment randomizes properties at multiple levels to prevent memorization while
preserving the causal structure being tested:

```
┌─────────────────────────────────────────────┐
│          INVARIANT CAUSAL STRUCTURE          │
│  (What the task tests — never randomized)   │
├─────────────────────────────────────────────┤
│         SURFACE RANDOMIZATION               │
│  Colors, textures, positions, sizes         │
│  → Tests visual generalization              │
├─────────────────────────────────────────────┤
│         STRUCTURAL RANDOMIZATION            │
│  Number of objects, layout topology,        │
│  causal graph structure                     │
│  → Tests structural generalization          │
├─────────────────────────────────────────────┤
│         PHYSICS RANDOMIZATION               │
│  Gravity, friction, mass, elasticity        │
│  → Tests physics generalization             │
├─────────────────────────────────────────────┤
│         TEMPORAL RANDOMIZATION              │
│  Delays, sequence ordering, speed           │
│  → Tests temporal reasoning                 │
└─────────────────────────────────────────────┘
```

### 6.2 Difficulty Curriculum

Each environment supports a difficulty parameter `d ∈ [0, 1]` that controls:

| Difficulty | Surface Variation | Structural Variation | Physics Variation | Temporal Pressure |
|------------|------------------|---------------------|-------------------|-------------------|
| 0.0 (easy) | Fixed colors/positions | Minimal objects | Earth-like | Unlimited time |
| 0.5 (medium) | Random visual features | Moderate complexity | ±20% physics | Moderate deadlines |
| 1.0 (hard) | High visual diversity | Maximum complexity | ±50% physics | Tight deadlines |

### 6.3 Anti-Memorization Guarantees

For each environment, we guarantee that:

1. **No two evaluation episodes share the same configuration** — hashed random seeds
2. **Surface features are never predictive** — color, texture, and position are
   decorrelated from task solution
3. **At least 3 axes of randomization per environment** — even if one is memorized,
   others prevent shortcutting
4. **Transfer conditions are mandatory** — every L2+ task has at least one transfer
   condition that tests whether the agent learned the rule vs. the correlation

---

## 7. Evaluation Protocol

### 7.1 Scoring Per Environment

Each environment produces a score vector:

```
Score = {
  "association":    float,   # Can the agent detect the statistical pattern?
  "intervention":   float,   # Can the agent predict outcomes of novel actions?
  "counterfactual": float,   # Can the agent reason about alternative outcomes?
  "transfer":       float,   # Does performance survive randomization?
  "efficiency":     float,   # How many trials to reach criterion?
}
```

### 7.2 Ladder Score

The overall Causal Ladder Score (CLS) summarizes an agent's position:

```
CLS = Σ_{task ∈ suite} w_task × level_score(task)

where level_score(task) = {
  1  if passes L1 criteria
  2  if passes L1 AND L2 criteria  
  3  if passes L1 AND L2 AND L3 criteria
}
```

### 7.3 Comparative Benchmarks

| Agent Type | Expected CLS Range | Reasoning |
|------------|-------------------|-----------|
| Random policy | 0.0–0.3 | Chance performance on L1 |
| Behavior cloning (VLA) | 0.8–1.3 | Strong L1, weak L2, no L3 |
| RL (PPO/SAC) | 1.0–1.8 | Can learn L2 through exploration, no L3 |
| Model-based RL | 1.5–2.2 | Better L2, some L3 through world model |
| Causal RL | 2.0–2.8 | Strong L2, some L3 |
| Human child (6 yr) | 2.5–3.0 | Full ladder |
| Human adult | 2.8–3.0 | Ceiling |

---

## 8. VLA Model Failure Predictions

### 8.1 Why VLAs Fail Above L1

Vision-Language-Action models (RT-2, Octo, OpenVLA, π₀) are fundamentally **associative**:

```
VLA: P(action | image, language_instruction)
```

This is a conditional probability — **Level 1** by definition. The model learns
*correlations* between visual observations, language instructions, and demonstrated actions.

### 8.2 Specific Failure Modes

| Environment | VLA Prediction | Reason |
|-------------|---------------|--------|
| **Trap-Tube** | Learns distance rule (like capuchins), fails inverted trap transfer | Cannot represent do(invert trap) → trap no longer functional |
| **Aesop's Fable** | May learn "drop object in tube" but fails sand/water discrimination | Cannot represent do(drop in sand) ≠ do(drop in water) without causal model |
| **A-not-B** | Perseverates to A after strong conditioning | P(reward\|reach A) dominates from training data |
| **Blicket Detector** | Cannot distinguish conjunctive from disjunctive causes | Requires interventional reasoning about causal graph structure |
| **Counterfactual Tool** | Cannot select correct tool without trial-and-error | Cannot represent P(success\|do(tool_B)) without experiencing tool_B |
| **Outcome Attribution** | Assigns cause to most salient/frequent factor | Cannot perform but-for counterfactual test |
| **Regret Paths** | Cannot transfer lesson from one fork to novel fork | Cannot represent "if I had gone right" — only "when I go left, I get X" |
| **Invisible Displacement** | Searches at last visible location | Cannot reason about unobserved causal history |

### 8.3 The Memorization Problem

Even with fine-tuning on task data, VLAs face a fundamental issue:

```
With randomization OFF:  VLA can memorize specific configurations
With randomization ON:   VLA performance drops to L1 levels

This gap = the "causal gap" = our primary metric
```

The **Causal Gap** for a model M on task T is:

```
CausalGap(M, T) = Performance(M, T, fixed) − Performance(M, T, randomized)
```

A truly causal agent should have CausalGap ≈ 0.
A purely associative agent will have CausalGap >> 0 on L2+ tasks.

---

## 9. References

### Developmental Psychology
1. **Piaget, J.** (1954). *The Construction of Reality in the Child*. Basic Books.
2. **Baillargeon, R.** (1987). Object permanence in 3.5- and 4.5-month-old infants. *Developmental Psychology*, 23(5), 655–664.
3. **Rovee-Collier, C.** (1969). The joy of kicking: Memories, motives, and mobiles. In *The Development of Memory in Infancy and Childhood* (pp. 350–358).
4. **Diamond, A.** (1985). Development of the ability to use recall to guide action, as indicated by infants' performance on AB. *Child Development*, 56(4), 868–883.
5. **Smith, L. B., Thelen, E., et al.** (1999). Knowing in the context of acting: The task dynamics of the A-not-B error. *Psychological Review*, 106(2), 235–260.
6. **Gopnik, A. & Sobel, D. M.** (2000). Detecting blickets: How young children use information about novel causal powers in categorization and induction. *Child Development*, 71(5), 1205–1222.
7. **Gopnik, A., Glymour, C., et al.** (2004). A theory of causal learning in children: Causal maps and Bayes nets. *Psychological Review*, 111(1), 3–32.
8. **Harris, P. L., German, T., & Mills, P.** (1996). Children's use of counterfactual thinking in causal reasoning. *Cognition*, 61(3), 233–259.
9. **German, T. P. & Nichols, S.** (2003). Children's counterfactual inferences about long and short causal chains. *Developmental Science*, 6(5), 514–523.
10. **Beck, S. R., et al.** (2006). Children's use of counterfactual thinking in tool innovation. *British Journal of Developmental Psychology*, 24(4), 791–803.
11. **Rafetseder, E., Schwitalla, M., & Perner, J.** (2010). Counterfactual reasoning: From childhood to adulthood. *Journal of Experimental Child Psychology*, 106(2–3), 261–277.
12. **Buchanan, D. W. & Sobel, D. M.** (2011). Mechanism-based causal reasoning in young children. *Child Development*, 82(6), 2053–2066.
13. **Scaife, M. & Bruner, J. S.** (1975). The capacity for joint visual attention in the infant. *Nature*, 253, 265–266.
14. **Baillargeon, R., Needham, A., & DeVos, J.** (1992). The development of young infants' intuitions about support. *Early Development and Parenting*, 1(2), 69–78.

### Primate Cognition
15. **Visalberghi, E. & Limongelli, L.** (1994). Lack of comprehension of cause-effect relations in tool-using capuchin monkeys. *Journal of Comparative Psychology*, 108(1), 15–22.
16. **Povinelli, D. J.** (2000). *Folk Physics for Apes: The Chimpanzee's Theory of How the World Works*. Oxford University Press.
17. **Seed, A. M., et al.** (2006). Investigating physical cognition in rooks. *Current Biology*, 16(7), 697–701.
18. **Call, J.** (2001). Object permanence in orangutans, chimpanzees, and children. *Journal of Comparative Psychology*, 115(2), 159–171.
19. **Köhler, W.** (1925). *The Mentality of Apes*. Kegan Paul.
20. **Tomasello, M., et al.** (2005). Understanding and sharing intentions: The origins of cultural cognition. *Behavioral and Brain Sciences*, 28, 675–691.

### Corvid Cognition
21. **Jelbert, S. A., et al.** (2014). Using the Aesop's fable paradigm to investigate causal understanding of water displacement by New Caledonian crows. *PLOS ONE*, 9(3), e92895.
22. **Taylor, A. H., et al.** (2010). An investigation into the cognition behind spontaneous string pulling in New Caledonian crows. *PLOS ONE*, 5(2), e9345.
23. **Heinrich, B. & Bugnyar, T.** (2005). Testing problem solving in ravens: String-pulling to reach food. *Ethology*, 111, 962–976.
24. **Kenward, B., et al.** (2011). Tool manufacture by naïve juvenile crows. *Nature*, 433, 121.
25. **Seed, A. M. & Call, J.** (2009). Causal knowledge for events and objects in animals. In *Rational Animals, Irrational Humans* (pp. 173–188). Keio University Press.

### Causal Inference & AI
26. **Pearl, J.** (2000). *Causality: Models, Reasoning, and Inference*. Cambridge University Press.
27. **Pearl, J. & Mackenzie, D.** (2018). *The Book of Why: The New Science of Cause and Effect*. Basic Books.
28. **Bareinboim, E., et al.** (2022). On Pearl's hierarchy and the foundations of causal inference. In *Probabilistic and Causal Inference: The Works of Judea Pearl* (ACM Books).
29. **Epstude, K. & Roese, N. J.** (2008). The functional theory of counterfactual thinking. *Personality and Social Psychology Review*, 12(2), 168–192.

### Comparative Psychology (Functional Fixedness & Tool Innovation)
30. **German, T. P. & Defeyter, M. A.** (2000). Immunity to functional fixedness in young children. *Psychonomic Bulletin & Review*, 7(4), 707–712.
31. **Vaesen, K.** (2012). The cognitive bases of human tool use. *Behavioral and Brain Sciences*, 35(4), 203–218.
32. **Osthaus, B., et al.** (2005). Dogs' understanding of their leash: Support for spatial contiguity in means-end reasoning. *Animal Cognition*, 8, 220–224.

### Classical Conditioning
33. **Pavlov, I. P.** (1927). *Conditioned Reflexes*. Oxford University Press.
34. **Rescorla, R. A. & Wagner, A. R.** (1972). A theory of Pavlovian conditioning: Variations in the effectiveness of reinforcement and nonreinforcement. In *Classical Conditioning II* (pp. 64–99).
