"""Assignment 2: a controller for the stochastic Island Logistics domain (work in progress)."""
import gc
import heapq
import itertools
import time
from array import array

START = time.monotonic()        # the time limit of a run includes the import of this file

import numpy as np

id = ["No numbers - I'm special!"]

RESET_STEPS = 5                 # the steps RESET takes; every other action takes 1
RESET = ("RESET",)


class Model:
    """The rules of the assignment (PDF, section 2), written from the read-only game object.

    A state here is compact: (trucks, ferries, packages), three tuples of int, in the order of the sorted IDs.
        trucks[i]    l      alive, standing at location l
                     n + j  alive, aboard ferry j
                     -1 - l dead, standing at location l
        ferries[j]   the port where the ferry is docked
        packages[k]  l      lying at location l
                     n + i  inside truck i
                     -1     delivered
    where n is the number of locations. The loads of the trucks and the number of trucks aboard a ferry follow
    from these. An action is a tuple: its name, then the indices (not IDs) of its trucks, ferries and packages,
    and locations as they are. encode() turns it into the string that the engine expects.
    """

    def __init__(self, game):
        self.n = int(game.locations)
        self.truck_ids = [int(t) for t in sorted(game.truck_capacity)]
        self.ferry_ids = [int(f) for f in sorted(game.ferry_capacity)]
        self.package_ids = [int(p) for p in sorted(game.package_weight)]
        self.truck_index = {t: i for i, t in enumerate(self.truck_ids)}
        self.ferry_index = {f: j for j, f in enumerate(self.ferry_ids)}
        self.package_index = {p: k for k, p in enumerate(self.package_ids)}
        self.neighbors = [sorted(int(b) for b in game.neighbors[a]) for a in range(self.n)]
        self.capacity = [game.truck_capacity[t] for t in self.truck_ids]
        self.success = [game.truck_success_prob[t] for t in self.truck_ids]
        self.death = [game.truck_death_prob[t] for t in self.truck_ids]
        self.ferry_ports = [sorted(int(l) for l in game.ferry_ports[f]) for f in self.ferry_ids]
        self.ferry_capacity = [game.ferry_capacity[f] for f in self.ferry_ids]
        self.ferry_success = [game.ferry_success_prob[f] for f in self.ferry_ids]
        self.weight = [game.package_weight[p] for p in self.package_ids]
        self.goal = [int(game.package_goal[p]) for p in self.package_ids]
        self.rewards = [tuple(game.package_rewards[p]) for p in self.package_ids]
        self.mean_reward = [sum(r) / len(r) for r in self.rewards]
        self.goal_reward = game.goal_reward
        self.initial = self.compact(game.initial_state)

    def compact(self, state):
        """The compact form of a state of the engine (PDF, section 4)."""
        trucks_t, ferries_t, packages_t, _ = state
        trucks = []
        for _, (kind, where), _, alive in trucks_t:
            if kind == "on":
                trucks.append(self.n + self.ferry_index[where])
            else:
                trucks.append(int(where) if alive else -1 - int(where))
        packages = [-1] * len(self.package_ids)
        for p, (kind, where) in packages_t:
            packages[self.package_index[p]] = self.n + self.truck_index[where] if kind == "in" else int(where)
        return tuple(trucks), tuple(int(port) for _, port, _ in ferries_t), tuple(packages)

    def encode(self, action):
        """The string of an action, built only from Python ints."""
        name, args = action[0], action[1:]
        trucks, ferries, packages = self.truck_ids, self.ferry_ids, self.package_ids
        if name == "RESET":
            return "RESET"
        if name == "DRIVE":
            ids = (trucks[args[0]], args[1], args[2])
        elif name in ("LOAD", "UNLOAD"):
            ids = (packages[args[0]], trucks[args[1]])
        elif name in ("BOARD", "DISEMBARK"):
            ids = (trucks[args[0]], ferries[args[1]])
        elif name == "SAIL":
            ids = (ferries[args[0]], args[1], args[2])
        else:                                                   # RESCUE
            ids = (packages[args[0]], trucks[args[1]], trucks[args[2]])
        return name + "{" + ",".join([str(int(i)) for i in ids]) + "}"

    def legal_actions(self, state):
        """Every legal action in the state. RESET is always legal and comes first."""
        trucks, ferries, packages = state
        n = self.n
        room = list(self.capacity)
        for k, place in enumerate(packages):
            if place >= n:
                room[place - n] -= self.weight[k]
        actions = [RESET]
        for j, port in enumerate(ferries):
            for other in self.ferry_ports[j]:
                if other != port:
                    actions.append(("SAIL", j, port, other))
        for i, here in enumerate(trucks):
            if here < 0:                                        # dead
                continue
            if here >= n:                                       # aboard a ferry
                actions.append(("DISEMBARK", i, here - n))
                continue
            for near in self.neighbors[here]:
                actions.append(("DRIVE", i, here, near))
            for j, port in enumerate(ferries):
                if port == here and trucks.count(n + j) < self.ferry_capacity[j]:
                    actions.append(("BOARD", i, j))
            for k, place in enumerate(packages):
                if place == n + i:
                    actions.append(("UNLOAD", k, i))
                elif place == -1 or self.weight[k] > room[i]:
                    continue
                elif place == here:
                    actions.append(("LOAD", k, i))
                elif place >= n and trucks[place - n] == -1 - here:
                    actions.append(("RESCUE", k, place - n, i))
        return actions

    def outcomes(self, state, action):
        """The distribution of a legal action: a list of (probability, package, finished, next state).

        package is the index of the package that the outcome delivers, or -1. finished says that it was the last
        one: goal_reward is then added and the next state is the initial one. Outcomes of probability 0 are left
        out, and the next states of different outcomes are different.
        """
        trucks, ferries, packages = state
        name = action[0]
        if name == "RESET":
            return [(1, -1, False, self.initial)]
        if name == "SAIL":
            _, j, port, target = action
            p = self.ferry_success[j]
            others = [port] + [l for l in self.ferry_ports[j] if l != port and l != target]
            results = [(p, target)] + [((1 - p) / len(others), l) for l in others]
            return [(q, -1, False, (trucks, ferries[:j] + (l,) + ferries[j + 1:], packages))
                    for q, l in results if q > 0]
        package, finished = -1, False
        if name in ("DRIVE", "BOARD"):
            i = action[1]
            here, dead = trucks[i], self.death[i]
            there = action[3] if name == "DRIVE" else self.n + action[2]
            success = (1 - dead) * self.success[i]
            fail = (1 - dead) * (1 - self.success[i])
            after = (trucks[:i] + (there,) + trucks[i + 1:], ferries, packages)
            broken = (trucks[:i] + (-1 - here,) + trucks[i + 1:], ferries, packages)
        else:
            broken, dead = None, 0
            if name == "DISEMBARK":
                i = action[1]
                after = (trucks[:i] + (ferries[action[2]],) + trucks[i + 1:], ferries, packages)
            else:
                k, i = action[1], action[-1]
                place = self.n + i                              # LOAD and RESCUE
                if name == "UNLOAD":
                    place = trucks[i]
                    if place == self.goal[k]:
                        package, place = k, -1
                left = packages[:k] + (place,) + packages[k + 1:]
                finished = package >= 0 and max(left) == -1
                after = self.initial if finished else (trucks, ferries, left)
            success, fail = self.success[i], 1 - self.success[i]
        results = [(success, package, finished, after), (fail, -1, False, state), (dead, -1, False, broken)]
        return [result for result in results if result[0] > 0]


    @staticmethod
    def steps_after(action, steps_left):
        """The steps left after an action: RESET takes 5 and may take the last ones; a goal costs nothing extra."""
        return max(0, steps_left - (RESET_STEPS if action[0] == "RESET" else 1))


class Plan:
    """Which trucks, ferries and packages a table may use, and which of their legal actions.

    choices(state) is B(s) without RESET: always a subset of the legal actions, and a function of the state alone.
    With reduced=False it is every legal action of the chosen trucks, ferries and packages. With reduced=True:
      * a package is unloaded only at its destination, and at once;
      * one truck works at a time: while a truck is loaded, aboard a ferry or between places, only it acts;
      * a truck moves only along a cheapest route to a place where it has something to do;
      * a ferry sails only with a truck aboard towards such a place, or empty to a truck that waits to board it.
    The rest is left out, which can lower the value of the table but cannot make it wrong.
    """
    DEATH_WEIGHT = 15           # the steps that a death is worth when routes are compared

    def __init__(self, model, trucks=None, packages=None, ferries=None, reduced=True):
        self.model, self.reduced = model, reduced
        self.trucks = frozenset(range(len(model.truck_ids)) if trucks is None else trucks)
        self.packages = frozenset(range(len(model.package_ids)) if packages is None else packages)
        self.ferries = frozenset(range(len(model.ferry_ids)) if ferries is None else ferries)
        if reduced:
            if ferries is None:
                self._drop_useless_ferries()
            self._measure()
            self.rest = set(model.initial[0]) | set(model.initial[2]) | set(model.goal)

    def choices(self, state):
        chosen = []
        for action in self.model.legal_actions(state):
            name = action[0]
            if name == "SAIL":
                good = action[1] in self.ferries
            elif name == "DRIVE":
                good = action[1] in self.trucks
            elif name in ("BOARD", "DISEMBARK"):
                good = action[1] in self.trucks and action[2] in self.ferries
            elif name == "RESET":
                good = False
            else:                                               # LOAD, UNLOAD, RESCUE: the acting truck is last
                good = action[1] in self.packages and action[-1] in self.trucks
            if good:
                chosen.append(action)
        return self._reduce(state, chosen) if self.reduced else chosen

    # ---- routes

    def _measure(self):
        """dist[i][g][l]: the weight of a cheapest route of truck i from l to g, by roads and the chosen ferries."""
        model = self.model
        self.drive_cost = [(1 + self.DEATH_WEIGHT * d) / s if s > 0 else float("inf")
                           for s, d in zip(model.success, model.death)]
        self.leave_cost = [1 / s if s > 0 else float("inf") for s in model.success]
        self.sail_cost = [1 / s if s > 0 else 10.0 for s in model.ferry_success]
        self.dist = {i: [self._distances(i, g) for g in range(model.n)] for i in self.trucks}

    def _distances(self, i, goal):
        model = self.model
        dist, queue = [float("inf")] * model.n, [(0.0, goal)]
        dist[goal] = 0.0
        while queue:
            d, l = heapq.heappop(queue)
            if d > dist[l]:
                continue
            steps = [(d + self.drive_cost[i], near) for near in model.neighbors[l]]
            for j in self.ferries:
                if l in model.ferry_ports[j]:
                    hop = d + self.drive_cost[i] + self.sail_cost[j] + self.leave_cost[i]
                    steps += [(hop, port) for port in model.ferry_ports[j]]
            for new, near in steps:
                if new < dist[near]:
                    dist[near] = new
                    heapq.heappush(queue, (new, near))
        return dist

    def _drop_useless_ferries(self):
        """Keep a smallest set of ferries (greedily, the least reliable go first) that keeps the route lengths
        between every two places that matter to the chosen trucks and packages."""
        model = self.model

        def lengths():
            self._measure()
            total = []
            for i in sorted(self.trucks):
                starts = [model.initial[0][i]]
                for k in sorted(self.packages):
                    if model.weight[k] <= model.capacity[i]:
                        total += [self.dist[i][model.initial[2][k]][model.initial[0][i]],
                                  self.dist[i][model.goal[k]][model.initial[2][k]]]
                        total += [self.dist[i][model.initial[2][q]][model.goal[k]] for q in sorted(self.packages)]
            return total
        want = lengths()
        for j in sorted(self.ferries, key=lambda j: (model.ferry_success[j], j)):
            kept = self.ferries
            self.ferries = kept - {j}
            if any(new > old + 1.5 for new, old in zip(lengths(), want)):
                self.ferries = kept

    def can_carry(self, i, k):
        """Whether truck i alone can bring package k from its start to its destination."""
        model = self.model
        return (model.weight[k] <= model.capacity[i]
                and self.dist[i][model.initial[2][k]][model.initial[0][i]] < float("inf")
                and self.dist[i][model.goal[k]][model.initial[2][k]] < float("inf"))

    # ---- the reduced choices

    def _reduce(self, state, actions):
        model = self.model
        trucks, ferries, packages = state
        n = model.n
        for action in actions:
            if action[0] == "UNLOAD" and trucks[action[2]] == model.goal[action[1]]:
                return [action]
        inside = [[] for _ in trucks]
        for k, place in enumerate(packages):
            if place >= n:
                inside[place - n].append(k)
        working = -1
        for i in self.trucks:
            here = trucks[i]
            if here >= 0 and (inside[i] or here >= n or here not in self.rest) and (working < 0 or i < working):
                working = i
        movers = [working] if working >= 0 else [i for i in self.trucks if trucks[i] >= 0]
        targets = {}
        for i in movers:
            room = model.capacity[i] - sum(model.weight[k] for k in inside[i])
            places = {model.goal[k] for k in inside[i]}
            for k in self.packages:
                place = packages[k]
                if place == -1 or model.weight[k] > room:
                    continue
                if place >= n:
                    place = -1 - trucks[place - n]              # in a dead truck, or negative: in a live one
                if place >= 0 and self.dist[i][model.goal[k]][place] < float("inf"):
                    places.add(place)
            targets[i] = [self.dist[i][g] for g in places]
        kept = []
        for action in actions:
            name = action[0]
            if name == "SAIL":
                _, j, port, other = action
                aboard = [i for i in movers if trucks[i] == n + j]
                if aboard:
                    good = any(self._best_port(i, j, port, other, dist) for i in aboard for dist in targets[i])
                else:
                    good = any(trucks[i] == other and self._worth_boarding(i, j, other, dist)
                               for i in movers for dist in targets[i])
            elif name == "UNLOAD":
                good = False
            elif name in ("LOAD", "RESCUE"):
                i = action[-1]
                good = i in targets and self.dist[i][model.goal[action[1]]][trucks[i]] < float("inf")
            else:
                i = action[1]
                if i not in targets:
                    continue
                if name == "DRIVE":
                    _, _, here, near = action
                    good = any(self.drive_cost[i] + dist[near] <= dist[here] + 1e-9 < float("inf") for dist in targets[i])
                elif name == "BOARD":
                    good = any(self._worth_boarding(i, action[2], trucks[i], dist) for dist in targets[i])
                else:                                           # DISEMBARK at the best port for some target
                    port = ferries[action[2]]
                    good = any(self._best_port(i, action[2], port, port, dist) for dist in targets[i])
            if good:
                kept.append(action)
        return kept

    def _worth_boarding(self, i, j, here, dist):
        hop = self.drive_cost[i] + self.sail_cost[j] + self.leave_cost[i]
        return any(hop + dist[port] <= dist[here] + 1e-9 < float("inf")
                   for port in self.model.ferry_ports[j] if port != here)

    def _best_port(self, i, j, port, choice, dist):
        """Whether choice is a cheapest port of ferry j, docked at port, for truck i aboard to leave at."""
        def cost(q):
            return dist[q] + (self.sail_cost[j] if q != port else 0)
        least = min(cost(q) for q in self.model.ferry_ports[j])
        return cost(choice) <= least + 1e-9 < float("inf")


class Table:
    """The value and the policy of a plan, for every state it can meet and every number of steps left.

    Backward dynamic programming over the steps left h (finite horizon Bellman backups):
        D(s, 0) = 0,   D(s, h) = max over a in B(s) of the expected reward of a + D(next state, steps after a).
    B(s) is RESET and plan.choices(s). A state that was found but not expanded because of the cap has only RESET.
    So the set of states is closed, and D is exactly the value of the stored policy in the full game.
    """

    def __init__(self, plan, horizon, cap=None, keep_values=False):
        self.plan, self.model, self.horizon = plan, plan.model, horizon
        self._build(cap)
        self._solve(keep_values)

    def _outcomes(self, state, action):
        return self.model.outcomes(state, action)

    def _build(self, cap):
        """Find the states and store the outcomes of their choices in flat arrays. Equal tuples are kept once."""
        model, choices, outcomes = self.model, self.plan.choices, self._outcomes
        once = {}
        index, order = {model.initial: 0}, [model.initial]
        self.actions = []                                       # for each expanded state, its choices
        gains, sizes = array("d"), array("i")                   # for each action: expected reward, outcomes
        chances, nexts = array("d"), array("i")                 # for each outcome: probability, next state
        collecting = gc.isenabled()
        gc.disable()                                            # no cycles are made here, only very many tuples
        for state in order:                                     # order grows while it is read
            if cap is not None and len(order) > cap:
                break
            chosen = tuple(choices(state))
            self.actions.append(once.setdefault(chosen, chosen))
            for action in chosen:
                gain, size = 0.0, 0
                for p, package, finished, after in outcomes(state, action):
                    if package >= 0:
                        gain += p * (model.mean_reward[package] + (model.goal_reward if finished else 0))
                    where = index.get(after)
                    if where is None:
                        where = len(order)
                        after = tuple([once.setdefault(part, part) for part in after])
                        index[after] = where
                        order.append(after)
                    chances.append(p)
                    nexts.append(where)
                    size += 1
                gains.append(gain)
                sizes.append(size)
        if collecting:
            gc.enable()
        self.index = index
        self.size, self.expanded = len(order), len(self.actions)
        self.capped = self.expanded < self.size
        self.edges = len(chances)
        self._gains, self._sizes, self._chances, self._nexts = map(np.array, (gains, sizes, chances, nexts))

    def _solve(self, keep_values):
        """One layer is a few numpy operations: states with the same number of choices form a block."""
        n, horizon = self.size, self.horizon
        counts = np.fromiter((len(c) for c in self.actions), dtype=np.int64, count=self.expanded)
        first = np.concatenate(([0], np.cumsum(counts)))
        blocks, order, at = [], [], 0                           # (the states, the slice of their actions, how many each)
        for k in np.unique(counts):
            if k == 0:
                continue
            states = np.flatnonzero(counts == k)
            order.append((first[states][:, None] + np.arange(k)).ravel())
            blocks.append((states, at, at + k * len(states), int(k)))
            at += k * len(states)
        order = np.concatenate(order) if order else np.zeros(0, dtype=np.int64)
        sizes = self._sizes[order]
        at = np.concatenate(([0], np.cumsum(self._sizes, dtype=np.int64)))[order]
        gains = self._gains[order]
        columns = []                                            # outcome c of every action that has more than c
        for c in range(int(sizes.max(initial=0))):
            who = np.flatnonzero(sizes > c)
            columns.append((who, self._chances[at[who] + c], self._nexts[at[who] + c].astype(np.int64),
                            len(who) == len(sizes)))
        self._gains = self._sizes = self._chances = self._nexts = None
        kind = np.uint8 if counts.max(initial=0) < 255 else np.uint16
        self.policy = np.zeros((horizon + 1, n), dtype=kind)    # 0 is RESET, c + 1 is choice c of the state
        self.start_values = [0.0]                               # D(initial state, h) for every h
        values = np.zeros(n)
        self.values = [values] if keep_values else None
        for h in range(1, horizon + 1):
            reset = self.start_values[self.model.steps_after(RESET, h)]
            q = gains.copy()
            for who, p, after, every in columns:
                if every:
                    q += p * values[after]
                else:
                    q[who] += p * values[after]
            new = np.full(n, reset)
            for states, low, high, k in blocks:
                part = q[low:high].reshape(-1, k)
                best = part.argmax(axis=1)
                top = part[np.arange(len(states)), best]
                better = top > reset
                new[states[better]] = top[better]
                self.policy[h, states[better]] = best[better] + 1
            values = new
            self.start_values.append(float(values[0]))
            if keep_values:
                self.values.append(values)

    @property
    def value(self):
        return self.start_values[-1]

    def action(self, state, steps_left):
        where = self.index[state]
        choice = int(self.policy[steps_left, where])
        return RESET if choice == 0 else self.actions[where][choice - 1]


class Controller:
    """Stochastic Island Logistics controller. See the assignment PDF for the rules."""

    def __init__(self, game):
        self.game = game
        self.model = Model(game)
        self.fallbacks = 0              # times the safety net replaced the policy; the tests require 0
        self.fallback_reason = None
        self.table = self._choose_table()

    # The work of the constructor is counted in estimated seconds (measured once, on a fast laptop), not by the clock,
    # so the same problem gets the same table everywhere. The clock only stops the search on a very slow machine.
    STATE_COST, EDGE_COST, LAYER_COST, CALL_COST = 1.2e-5, 1.5e-6, 7e-9, 2e-5
    MAX_POLICY_BYTES = 10 ** 8

    def _choose_table(self):
        """The table with the largest value from the initial state, among the plans that the budget allows to try."""
        model, horizon = self.model, int(self.game.horizon)
        limit = 0.5 * horizon + 20
        self._budget, self._stop = 0.13 * limit, START + 0.4 * limit
        self.tried = []
        trucks, packages = range(len(model.truck_ids)), range(len(model.package_ids))
        best = Table(Plan(model, (), (), ()), horizon)          # only RESET: always possible
        everything = Plan(model)
        able = {i: [k for k in packages if everything.can_carry(i, k)] for i in trucks}

        def attempt(i_set, k_set, share, reduced=True):
            nonlocal best
            i_set, k_set = frozenset(i_set), frozenset(k_set)
            if (i_set, k_set, reduced) in seen or self._budget <= 0 or time.monotonic() > self._stop:
                return None
            seen.add((i_set, k_set, reduced))
            per_state = self.STATE_COST + 4 * (self.EDGE_COST + self.LAYER_COST * horizon)
            cap = int(min(share * self._budget / per_state, self.MAX_POLICY_BYTES / (horizon + 1)))
            table = Table(Plan(model, i_set, k_set, reduced=reduced), horizon, max(cap, 100))
            self._budget -= (self.STATE_COST * table.expanded + self.CALL_COST * horizon
                             + table.edges * (self.EDGE_COST + self.LAYER_COST * horizon))
            self.tried.append((sorted(i_set), sorted(k_set), reduced, table.size, table.capped, table.value))
            if table.value > best.value:
                best = table
            return table
        seen = set()
        carried = {k for i in trucks for k in able[i]}
        helpers = [i for i in trucks if able[i]]
        whole = attempt(helpers, carried, 0.4)
        if whole is not None and not whole.capped:
            if len(helpers) == len(trucks) and whole.size < 5000:
                attempt(trucks, packages, 0.8, reduced=False)
            return best
        for i in helpers:                                       # one truck, one package
            for k in able[i]:
                attempt([i], [k], 0.1)
        for size in range(1, len(helpers)):                     # every package, few trucks: for the goal reward
            for some in itertools.combinations(helpers, size):
                if {k for i in some for k in able[i]} == carried:
                    attempt(some, carried, 0.15)
        while True:                                             # grow the best plan by one truck or one package
            base = best
            i_set, k_set = base.plan.trucks, base.plan.packages
            for k in sorted(carried - k_set):
                attempt(i_set, k_set | {k}, 0.15)
            for i in helpers:
                if i not in i_set:
                    attempt(i_set | {i}, k_set, 0.15)
            if best is base:
                return best

    def choose_next_action(self, state):
        """Return one legal action string. Whatever _decide does, the string returned is legal."""
        try:
            compact = self.model.compact(state)
            action = self._decide(compact, self.game.get_steps_left())
            if action in self.model.legal_actions(compact):
                return self.model.encode(action)
            reason = f"illegal action {action!r} in {state!r}"
        except Exception as error:
            reason = repr(error)
        self.fallbacks += 1
        self.fallback_reason = reason
        return "RESET"

    def _decide(self, state, steps_left):
        return self.table.action(state, steps_left)
