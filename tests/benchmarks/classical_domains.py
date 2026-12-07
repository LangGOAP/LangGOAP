"""Classical STRIPS benchmark domains for the GOAP planner (#156).

Four standard planning benchmarks encoded cleanly in LangGOAP's
``(key, value)`` state model:

1. **Independent chains** (``N x L``) — ``N`` disjoint precondition chains of
   length ``L``.  Blind goal-count A* expands the full ``(L + 1)^N`` product
   space; additive / LM-cut heuristics and partial-order reduction solve it
   linearly in ``N * L``.
2. **Blocks world** — stacking and unstacking blocks with a single robot arm
   (includes the classic Sussman anomaly and 4/5-block rearrangements).
3. **Gripper** — a robot with two grippers transporting ``N`` balls from room
   A to room B.  Picking up and dropping distinct balls commutes, creating
   combinatorial interleaving without partial-order reduction.
4. **Logistics** — packages moved within cities by trucks and between city
   airports by an airplane.

All builders return ``(actions, goal, start)`` with deterministic ordering
and zero external I/O.
"""

from __future__ import annotations

from typing import Any

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec
from langgoap.state import PlanningState

DomainProblem = tuple[list[ActionSpec], GoalSpec, PlanningState]


def independent_chains(
    n_chains: int,
    length: int,
    *,
    chain_costs: tuple[float, ...] | None = None,
) -> DomainProblem:
    """``n_chains`` disjoint precondition chains, each of ``length`` steps."""
    actions: list[ActionSpec] = []
    for c in range(n_chains):
        step_cost = chain_costs[c] if chain_costs is not None else 1.0
        for s in range(length):
            pre = {f"c{c}_{s - 1}": True} if s > 0 else {}
            eff = {f"c{c}_{s}": True}
            actions.append(
                ActionSpec(
                    name=f"a{c}_{s}",
                    preconditions=pre,
                    effects=eff,
                    cost=step_cost,
                )
            )
    goal = GoalSpec(conditions={f"c{c}_{length - 1}": True for c in range(n_chains)})
    start = PlanningState.from_dict({})
    return actions, goal, start


def blocks_world(
    initial_stacks: list[list[str]],
    goal_conditions: dict[str, Any],
) -> DomainProblem:
    """Classic single-arm Blocks World encoded with multi-valued facts.

    Each stack in *initial_stacks* is listed bottom-to-top (e.g.
    ``[["a", "c"], ["b"]]`` puts ``c`` on ``a`` and ``a``, ``b`` on the
    table — the Sussman anomaly).

    State keys:
    - ``on_<x>``: ``"table"``, ``"hand"``, or another block name ``"<y>"``
    - ``clear_<x>``: ``True`` / ``False``
    - ``holding``: ``None`` or held block name ``"<x>"``
    """
    blocks = [b for stack in initial_stacks for b in stack]
    init: dict[str, Any] = {"holding": None}
    for stack in initial_stacks:
        for idx, b in enumerate(stack):
            init[f"on_{b}"] = "table" if idx == 0 else stack[idx - 1]
            init[f"clear_{b}"] = idx == len(stack) - 1

    actions: list[ActionSpec] = []
    for x in blocks:
        # pick-up from table
        actions.append(
            ActionSpec(
                name=f"pickup_{x}",
                preconditions={
                    f"on_{x}": "table",
                    f"clear_{x}": True,
                    "holding": None,
                },
                effects={
                    f"on_{x}": "hand",
                    f"clear_{x}": False,
                    "holding": x,
                },
                cost=1.0,
            )
        )
        # put-down on table
        actions.append(
            ActionSpec(
                name=f"putdown_{x}",
                preconditions={"holding": x},
                effects={
                    f"on_{x}": "table",
                    f"clear_{x}": True,
                    "holding": None,
                },
                cost=1.0,
            )
        )
        for y in blocks:
            if x == y:
                continue
            # unstack x from y
            actions.append(
                ActionSpec(
                    name=f"unstack_{x}_from_{y}",
                    preconditions={
                        f"on_{x}": y,
                        f"clear_{x}": True,
                        "holding": None,
                    },
                    effects={
                        f"on_{x}": "hand",
                        f"clear_{x}": False,
                        f"clear_{y}": True,
                        "holding": x,
                    },
                    cost=1.0,
                )
            )
            # stack x onto y
            actions.append(
                ActionSpec(
                    name=f"stack_{x}_on_{y}",
                    preconditions={
                        "holding": x,
                        f"clear_{y}": True,
                    },
                    effects={
                        f"on_{x}": y,
                        f"clear_{x}": True,
                        f"clear_{y}": False,
                        "holding": None,
                    },
                    cost=1.0,
                )
            )

    return actions, GoalSpec(conditions=goal_conditions), PlanningState.from_dict(init)


def sussman_anomaly() -> DomainProblem:
    """Classic 3-block Sussman anomaly (optimal plan length = 6)."""
    return blocks_world(
        [["a", "c"], ["b"]],
        {"on_a": "b", "on_b": "c", "on_c": "table"},
    )


def gripper(n_balls: int) -> DomainProblem:
    """Robot with left/right grippers moving ``n_balls`` from room A to room B.

    State keys:
    - ``robot_at``: ``"room_a"`` or ``"room_b"``
    - ``ball_<i_loc>``: ``"room_a"``, ``"room_b"``, ``"left"``, or ``"right"``
    - ``free_left`` / ``free_right``: ``True`` / ``False``
    """
    rooms = ("room_a", "room_b")
    grippers = ("left", "right")
    init: dict[str, Any] = {
        "robot_at": "room_a",
        "free_left": True,
        "free_right": True,
    }
    goal_conds: dict[str, Any] = {}
    for i in range(n_balls):
        init[f"ball_{i}"] = "room_a"
        goal_conds[f"ball_{i}"] = "room_b"

    actions: list[ActionSpec] = [
        ActionSpec(
            name="move_a_to_b",
            preconditions={"robot_at": "room_a"},
            effects={"robot_at": "room_b"},
            cost=1.0,
        ),
        ActionSpec(
            name="move_b_to_a",
            preconditions={"robot_at": "room_b"},
            effects={"robot_at": "room_a"},
            cost=1.0,
        ),
    ]
    for i in range(n_balls):
        for r in rooms:
            for g in grippers:
                actions.append(
                    ActionSpec(
                        name=f"pick_b{i}_{r}_{g}",
                        preconditions={
                            "robot_at": r,
                            f"ball_{i}": r,
                            f"free_{g}": True,
                        },
                        effects={
                            f"ball_{i}": g,
                            f"free_{g}": False,
                        },
                        cost=1.0,
                    )
                )
                actions.append(
                    ActionSpec(
                        name=f"drop_b{i}_{r}_{g}",
                        preconditions={
                            "robot_at": r,
                            f"ball_{i}": g,
                        },
                        effects={
                            f"ball_{i}": r,
                            f"free_{g}": True,
                        },
                        cost=1.0,
                    )
                )
    return actions, GoalSpec(conditions=goal_conds), PlanningState.from_dict(init)


def logistics(n_cities: int = 2, n_packages: int = 2) -> DomainProblem:
    """Classical Logistics: intra-city trucks + inter-city airplane.

    Each city ``c`` has two locations: ``depot_<c>`` and ``airport_<c>``,
    with one truck ``truck_<c>`` starting at ``depot_<c>``.
    One airplane ``plane`` starts at ``airport_0``.
    Package ``p`` starts at ``depot_<p % n_cities>`` and must be delivered
    to ``depot_<(p + 1) % n_cities>``.
    """
    init: dict[str, Any] = {"plane_at": "airport_0"}
    goal_conds: dict[str, Any] = {}
    for c in range(n_cities):
        init[f"truck_{c}_at"] = f"depot_{c}"
    for p in range(n_packages):
        src_city = p % n_cities
        dst_city = (p + 1) % n_cities
        init[f"pkg_{p}_at"] = f"depot_{src_city}"
        goal_conds[f"pkg_{p}_at"] = f"depot_{dst_city}"

    actions: list[ActionSpec] = []

    # Intra-city truck movement
    for c in range(n_cities):
        depot, airport = f"depot_{c}", f"airport_{c}"
        actions.append(
            ActionSpec(
                name=f"drive_t{c}_to_airport",
                preconditions={f"truck_{c}_at": depot},
                effects={f"truck_{c}_at": airport},
                cost=1.0,
            )
        )
        actions.append(
            ActionSpec(
                name=f"drive_t{c}_to_depot",
                preconditions={f"truck_{c}_at": airport},
                effects={f"truck_{c}_at": depot},
                cost=1.0,
            )
        )

    # Inter-city airplane movement
    for src in range(n_cities):
        for dst in range(n_cities):
            if src == dst:
                continue
            actions.append(
                ActionSpec(
                    name=f"fly_{src}_to_{dst}",
                    preconditions={"plane_at": f"airport_{src}"},
                    effects={"plane_at": f"airport_{dst}"},
                    cost=1.0,
                )
            )

    # Load / unload packages on trucks and plane
    for p in range(n_packages):
        for c in range(n_cities):
            for loc in (f"depot_{c}", f"airport_{c}"):
                actions.append(
                    ActionSpec(
                        name=f"load_p{p}_t{c}_at_{loc}",
                        preconditions={
                            f"pkg_{p}_at": loc,
                            f"truck_{c}_at": loc,
                        },
                        effects={f"pkg_{p}_at": f"in_truck_{c}"},
                        cost=1.0,
                    )
                )
                actions.append(
                    ActionSpec(
                        name=f"unload_p{p}_t{c}_at_{loc}",
                        preconditions={
                            f"pkg_{p}_at": f"in_truck_{c}",
                            f"truck_{c}_at": loc,
                        },
                        effects={f"pkg_{p}_at": loc},
                        cost=1.0,
                    )
                )
            airport = f"airport_{c}"
            actions.append(
                ActionSpec(
                    name=f"load_p{p}_plane_at_{airport}",
                    preconditions={
                        f"pkg_{p}_at": airport,
                        "plane_at": airport,
                    },
                    effects={f"pkg_{p}_at": "in_plane"},
                    cost=1.0,
                )
            )
            actions.append(
                ActionSpec(
                    name=f"unload_p{p}_plane_at_{airport}",
                    preconditions={
                        f"pkg_{p}_at": "in_plane",
                        "plane_at": airport,
                    },
                    effects={f"pkg_{p}_at": airport},
                    cost=1.0,
                )
            )

    return actions, GoalSpec(conditions=goal_conds), PlanningState.from_dict(init)


def road_grid(n: int) -> DomainProblem:
    """An ``n`` x ``n`` grid of towns joined by roads in both directions.

    Road costs vary deterministically (1.0 to 1.4), so every failed road
    has a detour of a definite cost and ties are rare.  The goal is the far
    corner from ``0,0``: a ``2(n - 1)``-step plan.  Used by the contingency
    replan tests and benchmarks (#255).
    """
    actions: list[ActionSpec] = []
    for i in range(n):
        for j in range(n):
            for di, dj, d in ((1, 0, 0), (0, 1, 1), (-1, 0, 2), (0, -1, 3)):
                ti, tj = i + di, j + dj
                if not (0 <= ti < n and 0 <= tj < n):
                    continue
                actions.append(
                    ActionSpec(
                        name=f"road_{i}_{j}_to_{ti}_{tj}",
                        preconditions={"at": f"{i},{j}"},
                        effects={"at": f"{ti},{tj}"},
                        cost=1.0 + ((i * 7 + j * 3 + d) % 5) / 10,
                    )
                )
    goal = GoalSpec(conditions={"at": f"{n - 1},{n - 1}"})
    return actions, goal, PlanningState.from_dict({"at": "0,0"})
