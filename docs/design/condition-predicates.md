# Design: condition predicates, numeric effects and closed-world goals

Status: **proposal** (issue #157). Nothing here is implemented yet. This
document fixes the semantics and the order of work before any code lands.

## Problem

Preconditions, effects and goal conditions are `(key, value)` equality
matches on hashable values. Anything else needs a sensor that writes a
derived boolean. One production engine's sensor computes about 25 of
these, for example:

- `approval_ok = (not needs_approval) or approved`
- `compensated_if_late = (not late) or credited`
- thresholds: `kitchen_slow`, `alternative_faster`
- string enums (`kitchen: unpaid | cooking | late | ready | failed | ...`)
  that a membership test would express directly

Equality also has two surprises today:

- `1 == True` and `hash(1) == hash(True)`, so a goal `{"done": True}` is
  met by `done = 1`. The `frozenset` membership test in
  `PlanningState.satisfies` cannot tell them apart.
- A missing key never matches anything, including `False` or `None`. A
  goal `{"error": False}` is unmet in a state that never set `error`.

Derived flags work, but they move domain logic out of the catalog, where
the planner, the lint (#151) and `explain_no_plan` cannot see it.

## Goals and non-goals

Goals:

1. Let a condition value be a **closed algebra of predicates** over one
   key, usable in preconditions and goal conditions.
2. Allow **numeric effects** limited to assignment and
   increment/decrement, as PDDL 2.1 numeric fluents do.
3. Make **closed-world** goals explicit: `GoalSpec(closed_world=True)`.
4. Offer **type-strict equality**, so `True` no longer matches `1`.
5. Keep every existing catalog working unchanged, with the same plans.

Non-goals:

- Arbitrary callables as conditions. The planner must still hash
  conditions, prune by key, compute heuristics and explain failures; an
  opaque callable defeats all four. Resolvers and sensors remain the
  escape hatch.
- Conditions over several keys (`a < b`). These need a sensor, or a
  later design built on numeric fluents.
- Predicates in effects. An effect sets a value or changes a number; it
  does not assert a predicate.

## Proposed API

```python
from langgoap import ActionSpec, GoalSpec
from langgoap.predicates import Absent, AnyOf, Ge, In, Inc, Not

ActionSpec(
    "escalate",
    preconditions={
        "wait_minutes": Ge(20),          # threshold
        "kitchen": In("late", "failed"),  # enum membership
        "credited": Not(True),           # anything but True, missing included
        "ticket": Absent(),              # key not set
    },
    effects={"escalated": True, "contacts": Inc(1)},
)

GoalSpec(
    {"status": AnyOf(In("ready", "served"), Absent())},
    closed_world=True,
)
```

### The algebra

All predicates are frozen, hashable value objects with structural
equality, so they can live in `MappingProxyType` conditions and in
`frozenset`-backed caches. Each one tests a single key.

| Predicate | Holds when the key... | Notes |
|---|---|---|
| `v` (plain value) | is present and equals `v` | unchanged; strictness below |
| `Eq(v)` | is present and equals `v`, same type | explicit strict equality |
| `Gt(n)`, `Ge(n)`, `Lt(n)`, `Le(n)` | is present, numeric, and compares | `bool` is not numeric here |
| `In(v1, v2, ...)` | is present and equals one of the values | strict per value |
| `Not(p)` | does not satisfy `p` | a missing key satisfies `Not(v)` |
| `Absent()` | is not set | in a closed-world goal, also when set to `None` |
| `AnyOf(p1, p2, ...)` | satisfies at least one | disjunction over one key |

A plain value `p` inside `Not`, `In` or `AnyOf` means `Eq(p)`. Predicates do
not nest beyond `Not` and `AnyOf` over leaves; `Not(AnyOf(...))` is allowed,
`AnyOf(Not(AnyOf(...)))` is normalized to its leaves at construction time. The
algebra is closed: there is no user-defined predicate class.

### Numeric effects

```python
effects = {"attempts": Inc(1), "budget": Dec(cost), "phase": "review"}
```

`Inc(n)` and `Dec(n)` add or subtract a number. A plain value assigns it,
as today. This follows `unified-planning`'s `add_increase_effect` /
`add_decrease_effect` (PDDL 2.1 level 2), restricted to constant
operands: `Inc("other_key")` is out of scope.

Numeric effects make the state space infinite in principle. The planner
keeps its existing guard rails (blacklists, `max_actions`, the relevance
filter) and adds one rule: a numeric key read by a predicate is treated
as relevant, and its values are bounded by the predicates on it. Above the
largest threshold, all values are equivalent for planning, so the state
abstraction folds them together (see "Hashing" below).

### Closed world and strict equality

- `GoalSpec(closed_world=True)`: a missing key reads as `None` for this
  goal's conditions, so `{"error": None}` and `Absent()` hold when
  `error` was never set. It is per goal and opt-in. Preconditions stay
  open-world unless the action opts in with the same flag.
- Strict equality: under `Eq` and inside `In`, values match only when
  `type(a) is type(b) and a == b`, with `int`/`float` treated as one
  numeric type. Plain values keep today's behaviour in the first release
  and become strict after one minor release of `DeprecationWarning`,
  emitted only when a plan would change: the planner checks both
  semantics for plain values and warns when they disagree.

## What changes inside the planner

Every place that reads conditions today does `(k, v) in state.conditions`.
The change is one function, `holds(state, key, condition)`, used
everywhere, plus a precomputed fast path: catalogs with no predicate keep
the frozenset membership test, so the default path costs nothing extra.

| Component | Today | With predicates |
|---|---|---|
| `PlanningState.satisfies` | frozenset membership | membership for plain values, `holds` for predicates |
| Relevance pruning (`relevant_actions`) | key closure | unchanged: predicates are per key |
| `_is_reachable` | is `(k, v)` producible? | can any producible value of `k` satisfy the predicate? Numeric keys with `Inc`/`Dec` are reachable for `Gt`/`Ge`/`Lt`/`Le` in the matching direction |
| Count heuristic | counts unmet `(k, v)` | counts unmet conditions; `per_action` counts an action as covering a condition when one of its effect values satisfies it |
| Relaxed heuristics (#156) | facts are `(k, v)` | a predicate becomes one derived fact achieved by any effect value satisfying it; `Inc`/`Dec` achieve threshold facts after the number of steps the gap needs |
| Backward shortener | keeps actions whose effects feed later conditions | "feeds" means "an effect value satisfies the condition" |
| `explain_no_plan` | names unmet `(k, v)` | names the predicate (`wait_minutes >= 20`) and the values actions can produce |
| Lint (#151) | producibility by equality | the same producibility test as `_is_reachable`; a new `unsatisfiable-predicate` finding (`In()` empty, `Gt(5)` and `Lt(3)` together) |
| CSP / MCTS / repair / router | read conditions through `satisfies` | no change beyond `satisfies` |
| JSON state, checkpoints | plain values | world state stays plain values; a goal in `GoapState` (and an approval payload) encodes its predicates as tagged JSON (`{"__langgoap_predicate__": "Ge", "args": [20]}`) and decodes them on rehydration |

### Hashing and the state abstraction

`PlanningState` stays a `frozenset` of `(key, value)` pairs. For a numeric
key used by threshold predicates, the planner may fold values into the
intervals the thresholds define. For example, with `Ge(20)` and `Lt(5)` on
`wait_minutes`, the intervals are `<5`, `5..19` and `>=20`. Folding happens
in the search's duplicate detection only; the expected states recorded in
a `Plan` keep real values. Folding is an optimization behind a flag in the
first release, measured by a benchmark before it is enabled by default.

A `frozenset` compares `0 == False` and `1 == True`, so `{k: 0}` and
`{k: False}` are one state, which strict predicates tell apart (`Eq(False)`
does not hold for `0`). When a catalog or goal has a predicate, A* keys its
duplicate detection and no-op checks by `(key, type, value)`; the forward
shortener compares typed values and replays each kept action's
preconditions. Plain catalogs keep the untyped keys (phase 1, #227).

## Phasing

Each phase is one PR with its own integration tests, written first, and
`make check`:

1. **Predicates in goal conditions and preconditions** (`Eq`, `In`, `Not`,
   `Absent`, `AnyOf`, comparisons), with `satisfies`, `_is_reachable`, the
   count heuristic, the shortener and `explain_no_plan`. The fast path
   keeps the default benchmarks within noise. Done in #227; the
   disjunction is `AnyOf`, not `Any`, so it does not shadow `typing.Any`.
   Tests: every predicate
   against a brute-force evaluator on seeded random states; the sensor
   examples above rewritten as predicates, with the same plans.
2. **`closed_world=True`** on goals and actions. Done in #230.
3. **Lint and relaxed heuristics** (plus partial-order reduction) understand
   predicates, with exact `unsatisfiable-predicate` detection. Done in phase 3.
4. **Numeric effects** (`Inc`, `Dec`), with reachability by direction and
   a seeded comparison against exhaustive search on small bounded domains.
5. **Strict equality**: the warning release, then the switch.
6. **Interval folding** behind a flag, with a benchmark in
   `tests/benchmarks/`.

## Alternatives considered

- **Arbitrary callables as conditions.** These are the most expressive,
  and also opaque to hashing, pruning, heuristics and explanation, which
  is what the issue warns about. Rejected.
- **A PDDL front end via `unified-planning`.** It is complete, but it
  moves the catalog out of Python and adds a heavy dependency to the hot
  path. Interop (exporting a catalog to PDDL) stays possible on top of
  the algebra above.
- **Keep derived flags, and generate the sensors.** A helper could write
  the sensor from a predicate. It hides the predicate from the planner
  again, so explanations still say `approval_ok` instead of the
  condition.

## Open questions

- Should `Not(v)` on an open-world precondition match a missing key? This
  proposal says yes, since "not approved" holds before approval. The
  alternative is to require `AnyOf(Not(v), Absent())`.
- Should `Inc` on a missing key start from `0`, or be an error? PDDL
  leaves an unset numeric fluent undefined, and an effect on it is an
  error. This proposal starts from `0`, which is friendlier for counters,
  and adds a lint warning for an `Inc`/`Dec` on a key that no start state
  or assignment sets.
