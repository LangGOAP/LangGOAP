# Design: condition predicates, numeric effects and closed-world goals

Status: implemented (issue #157, phases 1 to 6); see "Phasing". This
document fixes the semantics and records the order of work.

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
| `v` (plain value) | is present and equals `v`, same type | strict since phase 5 |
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
as relevant, and its values are bounded by the predicates on it. For a key
that only grows (only `Inc` changes it; assignments may set it), all values
above the largest threshold are equivalent for planning, now and after any
further step, so A*'s duplicate detection folds them into one state; the
same holds below the smallest threshold for a key that only shrinks, and
for every value of a key no condition reads a number of. This is an exact
bisimulation, so A* stays optimal and an unreachable count (`Eq(5)` with
`Inc(2)` from `0`) is proved unreachable. A key a cost function may read is
not folded.

A key that both grows and shrinks has no such bound: two values above every
threshold differ in how many steps bring them back. Numeric planning with
increments and decrements is undecidable in general (Helmert 2002), so no
finite cut keeps every plan. The planner does not cut the space; a goal it
can reach is found as usual, and a search over such a key gives up after
`UNBOUNDED_NUMERIC_NODE_LIMIT` (100 000) expansions with a warning naming
the keys. An earlier draft searched these keys within a window around the
thresholds; the seeded comparison against exhaustive search found plans
that leave any such window (a counter raised as a side effect of steps
another key needs), so it was dropped.

### Closed world and strict equality

- `GoalSpec(closed_world=True)`: a missing key reads as `None` for this
  goal's conditions, so `{"error": None}` and `Absent()` hold when
  `error` was never set. It is per goal and opt-in. Preconditions stay
  open-world unless the action opts in with the same flag.
- Strict equality: values match only when `type(a) is type(b) and
  a == b`, with `int` and `float` treated as one numeric type (`1` meets
  `1.0`), `bool` not a number (`1` does not meet `True`), and tuples
  compared element by element. Phase 1 applied this under `Eq` and inside
  `In`; phase 5 applies it to plain values too, in one release with no
  flag and no deprecation period (the project has none before adoption);
  the CHANGELOG lists it under breaking changes. A `str` and a `StrEnum`
  member with the same value are different types, so they do not match.

## What changes inside the planner

Every place that reads conditions today does `(k, v) in state.conditions`.
The change is one function, `holds(state, key, condition)`, used
everywhere, plus a precomputed fast path: catalogs with no predicate keep
the frozenset membership test, so the default path costs nothing extra.

| Component | Today | With predicates |
|---|---|---|
| `PlanningState.satisfies` | frozenset membership | membership for plain values, `holds` for predicates |
| Relevance pruning (`relevant_actions`) | key closure | unchanged: predicates are per key |
| `_is_reachable` | is `(k, v)` producible? | can any producible value of `k` satisfy the predicate? Numeric keys with `Inc`/`Dec` are reachable in the matching direction from the start value (or a number an action assigns); step sizes are not modelled |
| Count heuristic | counts unmet `(k, v)` | counts unmet conditions; `per_action` counts an action as covering a condition when one of its effect values satisfies it |
| Relaxed heuristics (#156) | facts are `(k, v)` | a predicate becomes one derived fact achieved by any effect value satisfying it; `Inc`/`Dec` achieve, in one relaxed step, every condition fact some number satisfies (a lower bound on the steps the gap needs, so `h_max` and `lm_cut` stay admissible) |
| Backward shortener | keeps actions whose effects feed later conditions | "feeds" means "an effect value satisfies the condition"; an `Inc`/`Dec` feeds a condition it may satisfy and leaves it needed, and every earlier write to its key back to the closest assignment is kept |
| Partial-order reduction | interference by `(k, v)` | two `Inc`/`Dec` on one key commute; an `Inc`/`Dec` interferes with a precondition it may break |
| `explain_no_plan` | names unmet `(k, v)` | names the predicate (`wait_minutes >= 20`) and the values actions can produce |
| Lint (#151) | producibility by equality | the same producibility test as `_is_reachable`; a new `unsatisfiable-predicate` finding (`In()` empty, `Gt(5)` and `Lt(3)` together) |
| CSP / MCTS / repair / router | read conditions through `satisfies` | no change beyond `satisfies` |
| JSON state, checkpoints | plain values | world state stays plain values; a goal in `GoapState` (and an approval payload) encodes its predicates as tagged JSON (`{"__langgoap_predicate__": "Ge", "args": [20]}`) and decodes them on rehydration |

### Hashing and the state abstraction

`PlanningState` stays a `frozenset` of `(key, value)` pairs. For a numeric
key used by threshold predicates, the planner may fold values into the
intervals the thresholds define. For example, with `Ge(20)` and `Lt(5)` on
`wait_minutes`, the intervals are `<5`, `5`, `5..20`, `20` and `>20` (each
constant is its own interval, so a plain `{"x": 5}` condition still tells `5`
from `6`). Folding happens in the search's duplicate detection only; the
expected states recorded in a `Plan` keep real values. It is behind
`plan(..., fold_intervals=True)` (and `AStarStrategy(fold_intervals=True)`),
off by default: `tests/benchmarks/test_interval_folding_bench.py` shows it
pays when actions assign many numbers no condition tells apart and costs a
little per node otherwise.

Folding is exact only for keys that actions *assign*: an assignment does not
read the old value, so two numbers in one interval meet the same conditions
now and after any action. It is not applied to a key a cost function reads
(`cost_keys`, or a callable cost without them), nor when a dynamic effect is
in play. A key changed by `Inc`/`Dec` keeps phase 4's fold beyond its last
bound and is not folded between bounds: `x = 1` and `x = 2` lie in one
interval of `x >= 3`, but one `Inc(1)` takes only the second across, so
merging them would lose plans.

A `frozenset` compares `0 == False` and `1 == True`, so `{k: 0}` and
`{k: False}` would be one state. Since phase 5 `PlanningState.__eq__`
also compares each value's type class (bool, number, other), with the hash
unchanged, so they are two states. A* still checks conditions by frozenset
membership and keys duplicate detection by the frozenset when no key can
hold, or be compared with, two values that are `==` without being strictly
equal (checked once per search over the start, the conditions and the
static effects); otherwise it compares values strictly. The default
benchmarks stay within noise.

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
   Done in phase 4: `Inc`/`Dec` take a finite positive constant, a missing
   key counts from `0`, and a key holding a non-number raises `TypeError`.
   `ActionSpec.get_effects` returns the resolved numbers, so planning,
   simulation and execution (`effect_mode` declared, merged and observed,
   and values an `execute` or a dynamic effect returns) share one rule. Lint
   adds `unset-numeric-key` and `numeric-effect-on-non-number`.
5. **Strict equality** for plain values, everywhere conditions or values
   are compared: goals, preconditions, `PlanningState` equality, A*'s
   keys, the relaxed heuristics' facts, partial-order reduction, the CSP
   ordering, lint, `explain_no_plan`, and run-time change detection
   (sensors, the observer's deviation check, history deltas, the parallel
   executor's conflict check, the thread runtime's resume diff). Done in
   phase 5, in one release.
6. **Interval folding** behind a flag, with a benchmark in
   `tests/benchmarks/`. Done in phase 6: `fold_intervals=True` on `plan()`
   and `AStarStrategy`, for assignment-only numeric keys; off by default.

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
  error. Decided in phase 4: it starts from `0`, which is friendlier for
  counters, and lint reports `unset-numeric-key` for an `Inc`/`Dec` on a
  key that no start state or assignment sets.
