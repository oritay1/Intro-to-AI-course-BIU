"""Assignment 2: a controller for the stochastic Island Logistics domain.

Use of AI (as section 9 of the assignment asks):
- Claude Code (Anthropic, model Claude Opus 5.5), an AI coding agent, wrote the code of this file and the tests
  around it, and ran them, under my direction. I gave it the requirements and the working rules, and I approved or
  rejected every stage.
- Claude in the claude.ai chat (Anthropic) was my advisor and reviewer. It explained the agent's work to me,
  criticized it, and drafted the instructions that I sent to the agent.
- Separate Claude Code sessions, with no context of the work, reviewed the file as external checkers. The faults
  they found were fixed, except one that appears only with thousands of trucks, and the fixes went through all the
  tests again.
My part: I set the goals and the rules of the work. Among them: a written proof that the value of a table is the
value of the policy that is played, an independent exhaustive checker, and the same results as the official
checker. I decided what to adopt and what to drop, and I ran the checks on the university server myself. I
understand the design: the problem is solved as an MDP by backward dynamic programming (finite-horizon Bellman
backups) over a restricted set of actions, and the search chooses, within a time budget, the restriction whose
table has the largest value.
"""
import gc
import heapq
import itertools
import math
import re
import time
from array import array

START = time.monotonic()        # the time limit of a run includes the import of this file

import numpy as np

id = ["No numbers - I'm special!"]

FRESH = 5.0                     # seconds: a controller that is made later than this after the import is not the first run
RESET_STEPS = 5                 # the steps RESET takes; every other action takes 1
RESET = ("RESET",)
LONGEST_ID = 18                 # digits: the engine reads no longer number in an action
ACTION = re.compile(r"RESET|(?:DRIVE|LOAD|UNLOAD|BOARD|SAIL|DISEMBARK|RESCUE)"
                    r"\{(?:0|-?[1-9][0-9]{0,17})(?:,(?:0|-?[1-9][0-9]{0,17}))*\}")
TINY = 2.2250738585072014e-308  # below it a probability has lost its precision, and 1 / it may be infinite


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
        # what may appear in an action: the plans leave out every truck, ferry and package whose ID is too long
        self.trucks, self.ferries, self.packages = ([a for a, x in enumerate(ids) if abs(x) < 10 ** LONGEST_ID]
                                                    for ids in (self.truck_ids, self.ferry_ids, self.package_ids))
        # for the plans: the ferries of every port, the region of every place (what roads and all the ferries connect),
        # and what several plans share. work: the estimated seconds of all that is not the building of tables
        self.port_ferries = [[] for _ in range(self.n)]
        for j in self.ferries:
            for l in self.ferry_ports[j]:
                self.port_ferries[l].append(j)
        self.region = [-1] * self.n
        for seed in range(self.n):
            queue = [seed] if self.region[seed] < 0 else []
            while queue:
                l = queue.pop()
                if self.region[l] < 0:
                    self.region[l] = seed
                    queue += self.neighbors[l]
                    for j in self.port_ferries[l]:
                        if self.region[self.ferry_ports[j][0]] < 0 or self.region[self.ferry_ports[j][-1]] < 0:
                            queue += self.ferry_ports[j]
        self.routes, self.useful, self.work = {}, {}, 0.0
        self.limit = 0.5 * int(game.horizon) + 20               # seconds for the whole run
        self.row_cost = 5e-7 * (self.n + sum(map(len, self.neighbors)) + sum(map(len, self.ferry_ports)))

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


INFINITY = float("inf")


class Routes(dict):
    """dist[g][l]: the weight of a cheapest route of one truck from l to g, by roads and some of the ferries. The row of
    a destination g is computed when it is first needed, and its work is counted in model.work."""

    def __init__(self, model, drive, leave, sail, ferries):
        self.model, self.drive, self.leave, self.sail, self.ferries = model, drive, leave, sail, ferries

    def __missing__(self, goal):
        model, drive = self.model, self.drive
        dist, queue, left = [INFINITY] * model.n, [(0.0, goal)], set(self.ferries)
        dist[goal] = 0.0
        while queue:
            d, l = heapq.heappop(queue)
            if d > dist[l]:
                continue
            new = d + drive
            for near in model.neighbors[l]:
                if new < dist[near]:
                    dist[near] = new
                    heapq.heappush(queue, (new, near))
            for j in model.port_ferries[l]:
                if j in left:                                   # the first port that is reached is the best for all of them
                    left.remove(j)
                    new = d + drive + self.sail[j] + self.leave
                    for port in model.ferry_ports[j]:
                        if new < dist[port]:
                            dist[port] = new
                            heapq.heappush(queue, (new, port))
        model.work += model.row_cost
        self[goal] = dist
        return dist


class Plan:
    """Which trucks, ferries and packages a table may use, and which of their legal actions.

    choices(state) is B(s) without RESET: always a subset of the legal actions, and a function of the state alone.
    With reduced=False it is every legal action of the chosen trucks, ferries and packages. With reduced=True:
      * a package is unloaded only at its destination, and at once;
      * one truck works at a time: while a truck is loaded, aboard a ferry or between places, only it acts;
      * a truck moves only along a cheapest route to a place where it has something to do;
      * a ferry sails only with a truck aboard towards such a place, or empty to a truck that waits to board it.
    With fill=True (and reduced), a truck does not leave a place with a package of the current group that it can still
    take, and if it can take all that is there, the first one goes first.
    With hubs, places of hand-over: a truck in a hub may unload any package if another living truck is there too, a
    loaded truck in a hub rests, so others may work, and it leaves with every package that goes where its load goes.
    With a queue, an order of the trucks, only the first living truck that has something to do acts: the next ones wait
    where they are, and rescue what it leaves behind if it dies.
    With collect=True, a truck delivers only when there is no package of the current group that it can still take.
    With relay=True (and a queue and hubs), the packages are first gathered in the hub, each by the living truck that is
    nearest to it, and only then the first truck of the queue takes them on. The others wait in the hub.
    With groups, an ordered partition of the packages: only packages of the current group are loaded or rescued. The
    current group is the first one with a package that is not delivered yet, so it follows from the state.
    The rest is left out, which can lower the value of the table but cannot make it wrong.
    """
    DEATH_WEIGHT = 15           # the steps that a death is worth when routes are compared

    def __init__(self, model, trucks=None, packages=None, ferries=None, reduced=True, groups=None,
                 fill=False, hubs=(), queue=(), collect=False, relay=False):
        self.relay = relay
        self.queue, self.collect = tuple(queue), collect
        self.model, self.reduced, self.groups, self.fill, self.hubs = model, reduced, groups, fill, frozenset(hubs)
        self.trucks = frozenset(model.trucks if trucks is None else trucks)
        self.packages = frozenset(model.packages if packages is None else packages)
        self.ferries = frozenset(model.ferries if ferries is None else ferries)
        if reduced:
            if ferries is None:
                self._drop_useless_ferries(self.DROP_WORK * model.limit)
            self._measure()
            self.order, self._moves = sorted(self.trucks), {}
            if relay:
                self._find_gates()
            self.rest = set(model.initial[0]) | set(model.initial[2]) | set(model.goal) | self.hubs

    def current(self, packages):
        """The packages that may be loaded now."""
        for group in self.groups or ():
            for k in group:
                if packages[k] != -1:
                    return group
        return self.packages

    def choices(self, state):
        if self.reduced:
            return self._reduce(state)
        chosen, current = [], self.current(state[2])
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
                good = action[1] in (self.packages if name == "UNLOAD" else current) and action[-1] in self.trucks
            if good:
                chosen.append(action)
        return chosen

    # ---- routes

    def _measure(self):
        """dist[i][g][l]: the weight of a cheapest route of truck i from l to g, by roads and the chosen ferries."""
        model = self.model
        self.drive_cost = [(1 + self.DEATH_WEIGHT * d) / s if s > 0 else INFINITY for s, d in zip(model.success, model.death)]
        self.leave_cost = [1 / s if s > 0 else INFINITY for s in model.success]
        self.sail_cost = [1 / s if s >= TINY else 10.0 for s in model.ferry_success]
        self.dist = {}
        for i in self.trucks:                                   # they depend only on the truck and the ferries: shared by the plans
            key = i, self.ferries
            if key not in model.routes:
                model.routes[key] = Routes(model, self.drive_cost[i], self.leave_cost[i], self.sail_cost, self.ferries)
            self.dist[i] = model.routes[key]

    PAIR_COST = 6e-8            # the seconds of looking at one route, in the estimates below
    DROP_WORK = 0.005           # of the time limit: the most work that _drop_useless_ferries may take

    @staticmethod
    def places_of(model, packages):
        """The places that the routes of a plan for these packages lead to."""
        return {model.initial[2][k] for k in packages} | {model.goal[k] for k in packages}

    def _drop_useless_ferries(self, limit):
        """Keep a smallest set of ferries (greedily, the least reliable go first) that keeps the route lengths
        between every two places that matter to the chosen trucks and packages. If that is too much work, keep all the
        ferries of their regions."""
        model = self.model
        key = self.trucks, self.packages
        if key in model.useful:
            self.ferries = model.useful[key]
            return
        regions = {model.region[model.initial[0][i]] for i in self.trucks}
        self.ferries = frozenset(j for j in self.ferries if model.region[model.ferry_ports[j][0]] in regions)
        rows = len(self.places_of(model, self.packages))
        pairs = len(self.trucks) * len(self.packages) * (len(self.packages) + 2) * self.PAIR_COST
        tries = len(self.ferries) + 1 if self.ferries else 0
        if tries and tries * (len(self.trucks) * rows * model.row_cost + pairs) <= limit:
            model.work += tries * pairs

            def lengths():
                self._measure()
                total = []
                for i in sorted(self.trucks):
                    dist, start = self.dist[i], model.initial[0][i]
                    for k in sorted(self.packages):
                        if model.weight[k] <= model.capacity[i]:
                            total += [dist[model.initial[2][k]][start], dist[model.goal[k]][model.initial[2][k]]]
                            total += [dist[model.initial[2][q]][model.goal[k]] for q in sorted(self.packages)]
                return total
            want = lengths()
            for j in sorted(self.ferries, key=lambda j: (model.ferry_success[j], j)):
                kept = self.ferries
                self.ferries = kept - {j}
                if any(new > old + 1.5 for new, old in zip(lengths(), want)):
                    self.ferries = kept
        model.useful[key] = self.ferries

    def make_groups(self, size):
        """An ordered partition of the packages into groups of at most this size. A group starts with the package
        that is nearest to what came before, and takes the packages whose start and destination are nearest to it."""
        model, left, groups = self.model, set(self.packages), []
        model.work += 8 * self.PAIR_COST * len(self.trucks) * len(left) * (len(left) / size + 2) / 2

        def far(a, b):
            return min((self.dist[i][b][a] for i in self.trucks), default=0.0)

        def alone(k):
            start = min((self.dist[i][model.initial[2][k]][model.initial[0][i]] for i in self.trucks), default=0.0)
            return start + far(model.initial[2][k], model.goal[k])
        here = None
        while left:
            seed = min(left, key=lambda k: (alone(k) + (0 if here is None else far(here, model.initial[2][k])), k))
            apart = {k: far(model.initial[2][seed], model.initial[2][k]) + far(model.goal[seed], model.goal[k])
                     for k in left}
            near = sorted((k for k in left if apart[k] < float("inf")), key=lambda k: (k != seed, apart[k], k))
            groups.append(tuple(sorted(near[:size])))
            left -= set(groups[-1])
            here = model.goal[seed]
        return tuple(groups)

    # ---- the reduced choices

    def _reduce(self, state):
        model = self.model
        trucks, ferries, packages = state
        n, weight, goal = model.n, model.weight, model.goal
        inside = [[] for _ in trucks]
        for k, place in enumerate(packages):
            if place >= n:
                i = place - n
                if trucks[i] == goal[k]:
                    return [("UNLOAD", k, i)]
                inside[i].append(k)
        if self.queue:
            movers = [i for i in self.queue if trucks[i] >= 0]
        else:
            movers = []
            for i in self.order:
                here = trucks[i]
                if here >= 0:
                    if here not in self.hubs and (inside[i] or here >= n or here not in self.rest):
                        movers = [i]
                        break
                    movers.append(i)
        current, kept = self.current(packages), []
        if self.relay:
            kept = self._gather(state, inside, current)
            if kept:
                return kept
        for i in movers:
            here, dist = trucks[i], self.dist[i]
            room = model.capacity[i] - sum([weight[k] for k in inside[i]])
            places, loads = set(), []
            for k in current:
                place = packages[k]
                if place == -1 or weight[k] > room:
                    continue
                owner = -1
                if place >= n:
                    owner = place - n
                    place = -1 - trucks[owner]                  # in a dead truck, or negative: in a live one
                if place >= 0 and dist[goal[k]][place] < INFINITY:
                    places.add(place)
                    if place == here:
                        loads.append(("LOAD", k, i) if owner < 0 else ("RESCUE", k, owner, i))
            if not (places and self.collect):
                places.update([goal[k] for k in inside[i]])
            if not places:
                continue
            key = i, here, ferries, frozenset(places)
            moves = self._moves.get(key)
            if moves is None:
                moves = self._moves[key] = self._find_moves(*key)
            if here < n <= max(trucks):                         # another truck is aboard: is there room for this one?
                moves = [action for action in moves if action[0] != "BOARD"
                         or trucks.count(n + action[2]) < model.ferry_capacity[action[2]]]
            if self.queue and not moves and not loads:          # nothing to do for this one: the next in the queue
                continue
            hub = here in self.hubs
            if loads and self.fill:
                if not hub:
                    moves = ()
                    if len(loads) > 1 and sum([weight[action[1]] for action in loads]) <= room:
                        loads = [min(loads, key=lambda action: action[1])]
                elif not {goal[k] for k in inside[i]}.isdisjoint([goal[action[1]] for action in loads]):
                    moves = [action for action in moves if action[0] == "SAIL"]
            kept += loads
            if hub and not self.relay and any([trucks[q] == here for q in self.order if q != i]):
                kept += [("UNLOAD", k, i) for k in inside[i]]
            kept += moves
            if self.queue:
                break
        if len(movers) > 1:
            kept = list(dict.fromkeys(kept))                    # two trucks may want the same ferry
        return kept

    def _find_gates(self):
        """gate[i]: the hub of truck i. before[i][g]: the places from which its cheapest route to g passes there."""
        self.gate, self.before = {}, {}
        self.model.work += 2 * self.PAIR_COST * len(self.order) * len(self.model.goal) * self.model.n
        for i in self.order:
            dist, start = self.dist[i], self.model.initial[0][i]
            self.gate[i] = next((l for l in sorted(self.hubs) if dist[l][start] < INFINITY), -1)
            hub = self.gate[i]
            self.before[i] = {g: {l for l in range(self.model.n) if hub >= 0 and l != hub and g != hub
                                  and dist[hub][l] + dist[g][hub] <= dist[g][l] + 1e-9 < INFINITY}
                              for g in set(self.model.goal)}

    def _gather(self, state, inside, current):
        """The choices while a package is still on its way to the hub, or lies in a truck there that is not the first.
        An empty list means that everything is there."""
        model = self.model
        trucks, ferries, packages = state
        n, goal, weight = model.n, model.goal, model.weight
        alive = [i for i in self.queue if trucks[i] >= 0 and self.gate[i] >= 0]
        first, best = {}, None
        for i in alive:
            here, hub, before = trucks[i], self.gate[i], self.before[i]
            if here == hub:
                if hub not in first:
                    first[hub] = i
                elif inside[i]:                                 # hand over to the first truck in the hub
                    return [("UNLOAD", k, i) for k in inside[i][:1]]
            room = model.capacity[i] - sum([weight[k] for k in inside[i]])
            for k in current:
                place, owner = packages[k], -1
                if place < 0 or weight[k] > room:
                    continue
                if place >= n:
                    owner = place - n
                    place = -1 - trucks[owner]
                if place >= 0 and place in before[goal[k]]:
                    far = self.dist[i][place][here] if here < n else 0.0
                    rank = (here == hub, far, i, k)             # a truck in the hub goes out only if no other can
                    if best is None or rank < best[0]:
                        best = rank, i, place, ("LOAD", k, i) if owner < 0 else ("RESCUE", k, owner, i)
            places = (here,) if here < n else model.ferry_ports[here - n]
            if inside[i] and all([l in before[goal[k]] for k in inside[i] for l in places]):
                rank = (False, 0.0 if here >= n else 0.5, i, -1)                  # it brings its load to the hub
                if best is None or rank < best[0]:
                    best = rank, i, hub, None
        if best is None:
            return []
        _, i, place, load = best
        if place == trucks[i] and load is not None:
            return [load]
        moves = self._find_moves(i, trucks[i], ferries, (place,))
        return [action for action in moves if action[0] != "BOARD" or trucks.count(n + action[2]) < model.ferry_capacity[action[2]]]

    def _find_moves(self, i, here, ferries, places):
        """The moves of truck i (DRIVE, BOARD, DISEMBARK, SAIL) that are on a cheapest route to one of the places."""
        model, n = self.model, self.model.n
        targets, moves = [self.dist[i][g] for g in sorted(places)], []
        if here >= n:
            j = here - n
            port = ferries[j]
            if any(self._best_port(i, j, port, port, dist) for dist in targets):
                moves.append(("DISEMBARK", i, j))
            return moves + [("SAIL", j, port, other) for other in model.ferry_ports[j]
                            if other != port and any(self._best_port(i, j, port, other, dist) for dist in targets)]
        for near in model.neighbors[here]:
            if any(self.drive_cost[i] + dist[near] <= dist[here] + 1e-9 < INFINITY for dist in targets):
                moves.append(("DRIVE", i, here, near))
        for j in sorted(self.ferries):
            if model.ferry_capacity[j] > 0 and here in model.ferry_ports[j] and any(self._worth_boarding(i, j, here, dist) for dist in targets):
                moves.append(("BOARD", i, j) if ferries[j] == here else ("SAIL", j, ferries[j], here))
        return moves

    def best_hubs(self):
        """Up to two places where trucks may hand packages over. A place counts the packages whose cheapest route
        passes through it after their start; among equals, the nearest to the starts of the packages."""
        model, left, hubs = self.model, set(self.packages), []
        model.work += 4 * self.PAIR_COST * model.n * len(left) * len(self.trucks)

        def passes(k, l):
            start, goal = model.initial[2][k], model.goal[k]
            return l != start and l != goal and any(
                dist[l][start] + dist[goal][l] <= dist[goal][start] + 1e-9 < float("inf") for dist in self.dist.values())

        def far(k, l):
            return min(dist[l][model.initial[2][k]] for dist in self.dist.values())
        while len(hubs) < 2 and len(self.trucks) > 1:
            through = {l: [k for k in left if passes(k, l)] for l in range(model.n)}
            best = min(through, key=lambda l: (-len(through[l]), sum(far(k, l) for k in through[l]), l))
            if len(through[best]) < 2:
                break
            hubs.append(best)
            left -= set(through[best])
        return tuple(hubs)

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

    LEVELS = 4                  # the levels of a factor e in probability, see _build
    RAREST = 710                # no ratio of two floats has a larger log, except infinity (a tiny p)
    LOOK = 200                  # while plans are compared, only so many layers are computed
    PACKED = 14                 # two choices share a byte of the policy if no state has more choices than this

    def __init__(self, plan, horizon, cap=None, keep_values=False, keep_policy=True, most_work=None, stop=None):
        self.plan, self.model, self.horizon = plan, plan.model, horizon
        self.keep_values, self.keep_policy, self.cap = keep_values, keep_policy, cap
        self.most_work = most_work              # (seconds, per state, per outcome): a cap on the estimated work too
        self.stop, self.stopped = stop, False   # a time of the clock at which the building ends, and whether it did
        self._build(cap)
        self._solve()

    def drop(self):
        """Free the memory of a table that can be built again from its plan and cap."""
        self.index = self.actions = self._gains = self._sizes = self._chances = self._nexts = None

    def add_policy(self):
        """Solve again, over the whole horizon, and store the policy, for a table that was built only for its value."""
        if not self.keep_policy:
            self.keep_policy = True
            self._solve()
        return self

    def _outcomes(self, state, action):
        return self.model.outcomes(state, action)

    def _build(self, cap):
        """Find the states and store the outcomes of their choices in flat arrays. Equal tuples are kept once.

        The order matters only when the cap is reached: likely states go first. The level of a state is the least sum,
        over the paths to it, of -log(p / the probability of the likeliest outcome that changes the state). So a state
        with few deaths goes before one with many. After that the states are numbered: expanded ones, then the rest."""
        model = self.model
        once = {}
        index, order = {model.initial: 0}, [model.initial]
        self.actions = []                                       # for each expanded state, its choices
        gains, sizes = array("d"), array("i")                   # for each action: expected reward, outcomes
        chances, nexts = array("d"), array("i")                 # for each outcome: probability, next state
        collecting = gc.isenabled()
        gc.disable()                                            # no cycles are made here, only very many tuples
        try:
            ranks = self._expand(cap, once, index, order, gains, sizes, chances, nexts)
        finally:
            if collecting:
                gc.enable()
        self.size, self.expanded = len(order), len(self.actions)
        place = np.full(self.size, -1, dtype=np.int32)          # the new number of every state
        place[np.array(ranks, dtype=np.int64)] = np.arange(self.expanded)
        place[place < 0] = np.arange(self.expanded, self.size)
        self.index = dict(zip(index, place.tolist()))
        self.capped = self.expanded < self.size
        self.edges = len(chances)
        # views, not copies, of the arrays
        self._gains, self._chances = (np.frombuffer(a, dtype=np.float64) if a else np.zeros(0) for a in (gains, chances))
        self._sizes, self._nexts = (np.frombuffer(a, dtype=np.int32) if a else np.zeros(0, dtype=np.int32)
                                    for a in (sizes, nexts))
        self._nexts = place[self._nexts]
        self.plan._moves = {}                                   # only the building needs them

    def _expand(self, cap, once, index, order, gains, sizes, chances, nexts):
        """The loop of _build. Returns the states in the order in which they were expanded."""
        model, choices, outcomes = self.model, self.plan.choices, self._outcomes
        level, waiting, ranks, at = [0], [[0]], [], 0
        while at < len(waiting):
            if not waiting[at]:
                at += 1
                continue
            here = waiting[at].pop()
            if level[here] != at:                               # it was already expanded
                continue
            if cap is not None and len(order) > cap:
                break
            if self.most_work and self.most_work[1] * len(ranks) + self.most_work[2] * len(chances) > self.most_work[0]:
                break
            if self.stop is not None and not len(ranks) & 127 and time.monotonic() > self.stop:
                self.stopped = True
                break
            level[here] = -1
            ranks.append(here)
            state = order[here]
            chosen = tuple(choices(state))
            self.actions.append(once.setdefault(chosen, chosen))
            for action in chosen:
                results = outcomes(state, action)
                most = max([result[0] for result in results if result[3] != state], default=1.0)
                gain = 0.0
                for p, package, finished, after in results:
                    if package >= 0:
                        gain += p * (model.mean_reward[package] + (model.goal_reward if finished else 0))
                    rank = at if p >= most else at + int(self.LEVELS * min(math.log(most / p), self.RAREST) + 0.5)
                    where = index.get(after)
                    if where is None:
                        where = len(order)
                        after = tuple([once.setdefault(part, part) for part in after])
                        index[after] = where
                        order.append(after)
                        level.append(rank + 1)
                    if rank < level[where]:
                        level[where] = rank
                        while len(waiting) <= rank:
                            waiting.append([])
                        waiting[rank].append(where)
                    chances.append(p)
                    nexts.append(where)
                gains.append(gain)
                sizes.append(len(results))
        return ranks

    def _solve(self):
        """One layer is a few numpy operations on arrays that are allocated once. States with the same number of
        choices form a block; outcome c of all the actions is a column, filled with probability 0 where missing."""
        n, horizon = self.size, self.horizon if self.keep_policy or self.keep_values else min(self.horizon, self.LOOK)
        counts = np.fromiter((len(c) for c in self.actions), dtype=np.int32, count=self.expanded)
        first = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
        blocks, order, at = [], [], 0                           # (states, the slice of their actions, how many each)
        for k in np.unique(counts).tolist():
            if k == 0:
                continue
            states = np.flatnonzero(counts == k)
            order.append((first[states][:, None] + np.arange(k)).ravel())
            blocks.append((states, at, at + k * len(states), k))
            at += k * len(states)
        order = np.concatenate(order) if order else np.zeros(0, dtype=np.int64)
        sizes = self._sizes[order]
        at = np.concatenate(([0], np.cumsum(self._sizes, dtype=np.int64)))[order]
        gains = self._gains[order]
        full, rare = [], []                                     # columns of every action, or of the few that have it
        for c in range(int(sizes.max(initial=0))):
            who = np.flatnonzero(sizes > c)
            p, after = self._chances[at[who] + c], self._nexts[at[who] + c]
            if len(who) > len(sizes) // 4:
                p_all, after_all = np.zeros(len(sizes)), np.zeros(len(sizes), dtype=np.intp)
                p_all[who], after_all[who] = p, after
                full.append((p_all, after_all))
            else:
                rare.append((who, p, after.astype(np.intp)))
            del who, p, after
        del order, sizes, at, first
        if self.keep_policy:
            self._gains = self._sizes = self._chances = self._nexts = None
        most = int(counts.max(initial=0))
        self.packed = most <= self.PACKED
        if self.keep_policy:                                    # 0 is RESET, c + 1 is choice c of the state
            kind = np.uint8 if most < 255 else np.uint16
            self.policy = np.zeros((horizon + 1, (n + 1) // 2 if self.packed else n), dtype=kind)
            layer = np.zeros(n + n % 2, dtype=kind)
        self.start_values = [0.0]                               # D(initial state, h) for every h
        values, new = np.zeros(n), np.zeros(n)
        q, part = np.zeros(len(gains)), np.zeros(len(gains))
        self.values = [values.copy()] if self.keep_values else None
        for h in range(1, horizon + 1):
            reset = self.start_values[self.model.steps_after(RESET, h)]
            q[:] = gains
            for p, after in full:
                np.take(values, after, out=part, mode="clip")   # clip only avoids a hidden copy: after is in range
                np.multiply(part, p, out=part)
                np.add(q, part, out=q)
            for who, p, after in rare:
                q[who] += p * values[after]
            new[:] = reset
            if self.keep_policy:
                layer[:] = 0
            for states, low, high, k in blocks:
                options = q[low:high].reshape(-1, k)
                if self.keep_policy:
                    best = options.argmax(axis=1)
                    top = options[np.arange(len(states)), best]
                    layer[states] = np.where(top > reset, best + 1, 0)
                else:
                    top = options.max(axis=1)
                new[states] = np.maximum(top, reset)
            if self.keep_policy:
                self.policy[h] = layer[::2] | layer[1::2] << 4 if self.packed else layer[:n]
            values, new = new, values
            self.start_values.append(float(values[0]))
            if self.keep_values:
                self.values.append(values.copy())

    @property
    def value(self):
        """The value of the initial state. Without a policy and with a long horizon it is only an estimate, for the
        comparison of plans: from some layer on the value grows almost by a constant in every step."""
        values, half = self.start_values, self.LOOK // 2
        left = self.horizon - (len(values) - 1)
        return values[-1] + (left * (values[-1] - values[-1 - half]) / half if left else 0.0)

    def action(self, state, steps_left):
        where = self.index[state]
        if self.packed:
            choice = int(self.policy[steps_left, where >> 1]) >> 4 * (where & 1) & 15
        else:
            choice = int(self.policy[steps_left, where])
        return RESET if choice == 0 else self.actions[where][choice - 1]


class OnlyReset:
    """The table of last resort: RESET in every state. It uses no other class, so it cannot fail with them."""
    value, size = 0.0, 1

    def action(self, state, steps_left):
        return RESET


class Controller:
    """Stochastic Island Logistics controller. See the assignment PDF for the rules."""

    def __init__(self, game):
        self.game = game
        self.fallbacks = 0              # times the safety net replaced the policy; the tests require 0
        self.fallback_reason = None
        self.tried = []                 # what the search built, for the tests
        self._recipes = []              # (plan, cap, most_work) of the last tables that were the best, see _safe_table
        self.model = self.table = None
        now = time.monotonic()
        self._start = START if now - START < FRESH else now     # a run is never charged for the runs before it
        self.table = self._safe_table()

    def _safe_table(self):
        """The table of _choose_table. If anything in it fails, the best table that was built, built again from its
        recipe (the failure may have left the table itself half done), then the ones that were the best before it, then
        all of them with fewer and fewer states (there may be no memory for more), then only RESET."""
        try:
            self.model = Model(self.game)
            return self._choose_table()
        except Exception as error:                              # never expected; MemoryError is one too
            self._failed(error)
        for part, (plan, cap, most_work) in itertools.product((1, 4, 16, 64), self._recipes[::-1]):
            try:
                horizon = int(self.game.horizon)
                if time.monotonic() > self._start + 0.5 * (0.5 * horizon + 20):
                    break                                       # no time to build: RESET is better than a timeout
                return Table(plan, horizon, cap // part, most_work=most_work)
            except Exception as error:
                self._failed(error)
        return OnlyReset()

    def _failed(self, error):
        self.fallbacks += 1
        self.fallback_reason = repr(error)

    # The work of the constructor is counted in estimated seconds (measured once, on a fast laptop), not by the clock,
    # so the same problem gets the same table everywhere. The clock only stops the search on a very slow machine.
    STATE_COST, EDGE_COST, LAYER_COST, CALL_COST = 3e-6, 6e-7, 4e-9, 2e-5
    RAW_EDGE = 1.3              # an outcome of a plan without rules costs this much more than one with rules
    LARGE = 24                  # trucks, ferries and packages together: above it, building costs more for each state
    TABLE_COST = 3e-4           # for every table, however small
    PUSH_COST = 5e-6            # for every plan that _search_plans suggests
    SLACK = 2                   # the work of a plan with rules may be so many times the estimate of its cap
    HUB_WORK = 0.005            # of the time limit: the most work that one search for hubs may take
    BUDGET = 0.1              # of the time limit
    GROWTH_SHARE = 0.12         # of the budget, at most, for the plans that grow from one delivery
    FEW, SINGLES_SHARE = 5, 0.25  # with more trucks than FEW the search starts with the promising deliveries, see _search
    ROUNDS = ((0.01, 0.15), (0.05, 0.25), (0.3, 0.6), (0.8, 1.0))      # shares of the budget: the limit of one plan, and
                                # of what is left for the round, see _search_plans
    MOST_GAIN = 1.2             # the largest factor that a change is expected to add to the value
    RELAX_SHARE = 0.15          # of the rest, for the last step of _search_plans
    RELAY_SHARE, RELAYS = 0.04, 3  # an extra share of the budget for relays, and how many queues get one
    CLOSE, POLISHED = 0.9, 40   # _polish changes only plans whose value is at least this part of the best, and so many
    GROWTH = {("size", False): 3, ("size", True): 3, ("truck", False): 25, ("truck", True): 13, ("hubs", False): 4,
              ("hubs", True): 12}      # see _search_plans
    MOST_TEAMS = 3000           # the most teams that _search_plans goes over before it builds its first plan
    STATE_BYTES, MAX_BYTES = 600, 3e8

    def _choose_table(self):
        """The table with the largest value from the initial state, among the plans that the budget allows to try."""
        model, horizon = self.model, int(self.game.horizon)
        limit = model.limit
        self._budget, self._stop = self.BUDGET * limit, self._start + 0.4 * limit
        whole = self._budget
        trucks, packages = model.trucks, model.packages
        size = len(model.truck_ids) + len(model.ferry_ids) + len(model.package_ids)
        large = max(1.0, size / self.LARGE)
        self._state_cost, self._edge_cost = self.STATE_COST * large, self.EDGE_COST * large
        best = Table(Plan(model, (), (), ()), horizon)          # only RESET: always possible
        # what a truck can deliver alone: it can move, the package fits, and its region has both ends of the way
        start, region = model.initial[0], model.region
        able = {i: [k for k in packages if model.success[i] > 0 and model.weight[k] <= model.capacity[i]
                    and region[start[i]] == region[model.initial[2][k]] == region[model.goal[k]]] for i in trucks}
        carried = {k for i in trucks for k in able[i]}
        helpers = [i for i in trucks if able[i]]
        most = self.MAX_BYTES / (self.STATE_BYTES + (horizon + 1) / 2)
        seen, tried_cap, sizes, known = {}, {}, {}, {}
        charged = 0.0                                           # the part of model.work already taken from the budget
        recipe = None                                           # how to build best again, if it had to be dropped

        def hubs_of(i_set, k_set):
            key = frozenset(i_set), frozenset(k_set)
            if key not in known:                                # it needs the routes to every place
                work = model.n * len(i_set) * (model.row_cost + 4 * Plan.PAIR_COST * len(k_set))
                known[key] = Plan(model, i_set, k_set).best_hubs() if work <= self.HUB_WORK * limit and not self._late() else ()
            return known[key]

        def attempt(i_set, k_set, share, reduced=True, size=0, expected=0, fill=False, hubs=False, collect=False, queue=()):
            """Build and value one plan, with at most this share of the whole budget. With a size, the packages
            are handled in groups of at most this size. Returns (value, capped, states), or None if it was not built:
            the plan is expected to be over the cap, or the budget is over."""
            nonlocal best, recipe, charged
            key = frozenset(i_set), frozenset(k_set), reduced, size, fill, hubs, collect, tuple(queue)
            self._budget -= model.work - charged                # routes, groups and hubs since the last time
            charged = model.work
            budget = self._budget - self.LAYER_COST * horizon * best.edges
            if reduced:                                         # the routes that the plan may need
                budget -= len(i_set) * len(Plan.places_of(model, k_set)) * model.row_cost
            if budget <= 0 or self._late():
                return seen.get(key)
            # 3.5 edges for each state, fewer with a queue; the best table is solved once more, for its policy
            layers = self.LAYER_COST * (horizon + min(horizon, Table.LOOK))
            per_state = self._state_cost + (2.5 if queue else 3.5) * (self._edge_cost + layers)
            cap = max(100, int(min(min(share * whole, 0.95 * budget) / per_state, most if reduced else most / 2)))
            if key in seen and (not seen[key][1] or cap < 1.3 * tried_cap[key]):
                return seen[key]                                # it was complete, or this cap would change little
            if expected > cap:
                return None
            tried_cap[key] = cap
            if recipe is None and best.size > 0.2 * most:       # no room for two large tables at once
                recipe = best.plan, best.cap, best.most_work
                self._budget -= self._work(best)
                best.drop()
            plan = Plan(model, i_set, k_set, reduced=reduced, fill=fill, hubs=hubs_of(i_set, k_set) if hubs else (),
                        queue=queue, collect=collect, relay=bool(queue and hubs))
            if size:
                plan.groups = plan.make_groups(size)
            # the cap of states assumes 3.5 outcomes for each. Without rules there are many more, and each costs more to
            # find, so the estimated work of such a table is capped by the same budget. With rules there may be more too,
            # if a ferry has many ports
            work = min(share * whole, 0.95 * budget)
            most_work = ((self.SLACK * work, self._state_cost, self._edge_cost + layers) if reduced else
                         (work, self._state_cost, self.RAW_EDGE * (self._edge_cost + layers)))
            table = Table(plan, horizon, cap, keep_policy=False, most_work=most_work, stop=self._stop)
            if table.stopped:                                   # to build it again as it is, without the clock
                table.cap = cap = table.size - 1
            self._budget -= self._work(table)
            seen[key] = table.value, table.capped, table.size
            self.tried.append((sorted(i_set), sorted(k_set), size, table.size, table.capped, table.value, fill, hubs, collect, queue))
            if table.value > best.value:
                best, recipe = table, None
                self._recipes = self._recipes[-2:] + [(plan, cap, most_work)]
            return seen[key]

        if helpers:
            self._search(attempt, hubs_of, helpers, carried, able, lambda: best)
        if recipe is not None:
            return Table(recipe[0], horizon, recipe[1], most_work=recipe[2])
        return best.add_policy()

    def _work(self, table):
        """The estimated seconds of building and valuing a table once."""
        return (self.TABLE_COST + self._state_cost * table.expanded + self.CALL_COST * min(table.horizon, Table.LOOK)
                + table.edges * (self._edge_cost + self.LAYER_COST * min(table.horizon, Table.LOOK)))

    def _late(self):
        return time.monotonic() > self._stop

    def _search(self, attempt, hubs_of, helpers, carried, able, best):
        """The order in which plans are tried: one truck, then small sets that grow, then plans for all the packages."""
        if len(helpers) <= self.FEW:
            singles, alone = [(i, k) for i in helpers for k in able[i]], {}
            turn = helpers
        else:
            # many trucks: first the most promising single deliveries, then the most promising trucks, each with a part of
            # the budget that also pays for the routes. What is left is for the plans that come next
            whole, singles = self._budget, self._promising(helpers, able)
            for i, k in singles:
                if self._budget <= (1 - self.SINGLES_SHARE) * whole or self._late():
                    break
                attempt([i], [k], 0.01)
            turn, alone, singles = list(dict.fromkeys([i for i, _ in singles])), {}, []
        for i in turn:
            if len(helpers) > self.FEW and self._budget <= 0.5 * whole:
                break
            alone[i] = attempt([i], able[i], 0.1) or (0.0, True, 0)
        ranked = sorted(turn, key=lambda i: (-alone[i][0] if i in alone else 0.0, 0 if len(helpers) <= self.FEW else turn.index(i), i))
        if len(helpers) == 1 and not alone[helpers[0]][1]:
            return
        aside = (1 - self.GROWTH_SHARE) * self._budget
        self._budget -= aside
        self._grow(attempt, turn, carried, singles, best)
        self._budget += aside
        self._search_plans(attempt, hubs_of, ranked, carried, able)
        if best().size < 10000:                                  # a tiny map may do without any rule
            attempt(self.model.trucks, self.model.packages, 0.9, reduced=False)

    def _promising(self, helpers, able):
        """Every (truck, package) that the truck can deliver, the best guess of the reward for a step first: the mean reward
        over the weight of the way. The ways are measured once, for the most reliable truck, so it is cheap."""
        model, start = self.model, self.model.initial
        cost = {i: (1 + Plan.DEATH_WEIGHT * model.death[i]) / model.success[i] for i in helpers}
        least = min(helpers, key=lambda i: (cost[i], i))
        if cost[least] == INFINITY:
            return [(i, k) for i in helpers for k in able[i]]
        dist = Routes(model, cost[least], 1 / model.success[least], Plan(model, (), (), ()).sail_cost, frozenset(model.ferries))
        rows = []
        for i in helpers:
            for k in able[i]:
                way = dist[start[2][k]][start[0][i]] + dist[model.goal[k]][start[2][k]] + 2 * cost[least]
                value = model.mean_reward[k] / (way * (cost[i] / cost[least]) + RESET_STEPS)
                rows.append((-value, i, k))
        model.work += 4 * Plan.PAIR_COST * len(rows)
        return [(i, k) for _, i, k in sorted(rows)]

    def _grow(self, attempt, helpers, carried, singles, best):
        """The best single delivery, then one more truck or one more package as long as the value rises."""
        for i, k in singles:
            attempt([i], [k], 0.01)
        while True:
            base = best()
            i_set, k_set = base.plan.trucks, base.plan.packages
            for k in sorted(carried - k_set):
                attempt(i_set, k_set | {k}, 0.04)
            for i in helpers:
                if i not in i_set and k_set != carried:         # plans for all of them come later
                    attempt(i_set | {i}, k_set, 0.04)
            if best() is base:
                return

    def _search_plans(self, attempt, hubs_of, ranked, carried, able):
        """Best first search over the plans that handle every package. A plan here is (team, queue, size of the groups,
        hubs, collect, fill). It starts from small ones and changes one thing at a time. A change is expected to multiply
        the states by what the same kind of change did the last time (GROWTH at first), and the value by what it did
        lately (gain). The plan with the largest expected value is tried first. The search
        runs in rounds: a plan that is over the limit of one round waits for the next one, where the limit is larger."""
        model, start = self.model, self.model.initial[0]
        counts = {}
        for k in carried:
            counts[model.region[model.goal[k]]] = counts.get(model.region[model.goal[k]], 0) + 1
        whole = max(counts.values())                            # groups of this size are the separate regions
        whole = 0 if whole == len(carried) else whole           # 0: no groups
        biggest = whole or len(carried)
        growth, done, waiting, count, built, gain, leader = dict(self.GROWTH), {}, [], itertools.count(), {}, {}, {}
        whole_budget = self._budget
        # the order of a queue matters only inside a region
        part = {i: min(q for q in ranked if model.region[start[q]] == model.region[start[i]]) for i in ranked}

        def build(plan, share, expected=0):
            team, queue, size, hubs, collect, fill = plan
            result = attempt(team, carried, share, size=size, expected=expected, fill=fill, hubs=hubs, collect=collect,
                             queue=team if queue else ())
            if result is not None:
                built[plan] = result
            return result

        def push(value, change, plan):
            """Suggest a plan. It may come again from another plan, if that one is better or expects fewer states."""
            team, queue = plan[:2]
            model.work += self.PUSH_COST * (1 + len(team) / 10)
            plan = (tuple(sorted(team, key=part.get)) if queue else tuple(sorted(team)),) + plan[1:]
            expected = states_of(change)
            old = done.get(plan)
            if old is None or plan not in built and (value > old[0] or expected < old[1]):
                done[plan] = (value, expected) if old is None else (max(value, old[0]), min(expected, old[1]))
                heapq.heappush(waiting, (-done[plan][0], next(count), change, 0, plan))

        def states_of(change):
            if change is None:
                return 0
            kind, times, _, states = change
            return states * growth[kind] ** times

        def extend(plan, value, states):
            team, queue, size, hubs, collect, fill = plan
            same = (frozenset(team),) + plan[1:]                # in another order of the queue
            if leader.get(same, -1.0) >= value:
                return
            leader[same] = value
            changes = []                                        # (what changes, how many times, the new plan)
            if size and size != whole:
                changes.append(("size", max(1, biggest - size), (team, queue, whole, hubs, collect, fill)))
                if size + 1 < biggest:
                    changes.append(("size", 1, (team, queue, size + 1, hubs, collect, fill)))
            for i in ranked:
                if i not in team:
                    teams = [team + (i,), (i,) + team] if queue else [team + (i,)]
                    changes += [("truck", 1, (new, queue, size, hubs, collect, fill)) for new in teams]
            if not hubs and len(team) > 1 and hubs_of(team, carried):
                changes.append(("hubs", 1, (team, False, size, True, False, fill)))
            for name, times, new in changes:
                kind = name, queue
                push(value * min(max(gain.get(kind, 1.0), 1.0), self.MOST_GAIN), (kind, times, value, states), new)

        can = {i: frozenset(able[i]) for i in ranked}
        covers = lambda team: carried <= frozenset().union(*[can[i] for i in team])

        def cover(i):
            """A small team that starts with truck i and can carry everything: the most useful truck is added each time."""
            team, left = [i], carried - can[i]
            while left:
                team.append(max(ranked, key=lambda q: len(left & can[q])))              # the first one of the best
                left = left - can[team[-1]]
            return tuple(team)

        # every team of the least size, in every order; if there are too many, one good team from each truck
        if 2 ** len(ranked) <= self.MOST_TEAMS:
            least = min((n for n in range(1, len(ranked) + 1) if any(map(covers, itertools.combinations(ranked, n)))), default=0)
        else:
            least = min(len(cover(i)) for i in ranked)
        for queue in (True, False):
            for number in {least, max(2, least)} if 0 < least <= len(ranked) else ():
                if math.perm(len(ranked), number) <= self.MOST_TEAMS:
                    teams = (itertools.permutations if queue else itertools.combinations)(ranked, number)
                else:
                    teams = [cover(i) for i in ranked]
                for team in teams:
                    if covers(team):
                        push(0.0, None, (team, queue, 1, False, queue, True))
        aside = self.RELAX_SHARE * self._budget
        self._budget -= aside
        for limit, share in self.ROUNDS:
            late, keep, now = [], (1 - share) * self._budget, set()
            while waiting and self._budget > keep and not self._late():
                value, _, change, least_size, plan = heapq.heappop(waiting)
                if plan in now or plan in built and not built[plan][1]:
                    continue                                    # it came twice
                result = build(plan, limit, max(least_size, states_of(change)))
                if result is not None:
                    now.add(plan)
                if result is None or result[1]:                 # too large for this round
                    if result is not None:
                        value, least_size = min(value, -result[0]), int(1.3 * result[2])
                    late.append((value, next(count), change, least_size, plan))
                    continue
                if change is not None:
                    kind, times, before, states = change
                    growth[kind] = max(1.0, result[2] / states) ** (1 / times)
                    if before > 0:
                        gain[kind] = (gain.get(kind, 1.0) + (result[0] / before) ** (1 / times)) / 2
                extend(plan, result[0], result[2])
            waiting += late
            heapq.heapify(waiting)
        self._budget += aside
        # the rules of collect and fill saved states: is there room without them?
        ends = sorted((-value, states, plan) for plan, (value, capped, states) in built.items() if not capped)
        for value, states, (team, queue, size, hubs, collect, fill) in ends[:3]:
            if collect:
                result = build((team, queue, size, hubs, False, True), 0.8, 2 * states)
                states = result[2] if result else states
            build((team, queue, size, hubs, False, False), 0.8, 4 * states)
        # a relay: the best queues again, with the packages gathered in a hub first. It has its own small budget, so the
        # plans above do not depend on it
        left = self._budget                                     # what the plans above left is not for relays
        self._budget += self.RELAY_SHARE * whole_budget
        # every queue that was suggested, built or not (a relay has far fewer states, so a queue too large may fit)
        queues = sorted((-(built[plan][0] if plan in built else done[plan][0]), plan in built and built[plan][2], plan)
                        for plan in done if plan[1] and not plan[3] and len(plan[0]) > 1)
        for value, states, (team, queue, size, hubs, collect, fill) in queues[:self.RELAYS]:
            if hubs_of(team, carried):                          # without groups first: a relay keeps the order itself
                for each in dict.fromkeys((whole, size)):
                    if self._budget > left:
                        build((team, True, each, True, collect, fill), self.RELAY_SHARE)   # far fewer states than the queue
        self._polish(build, built, hubs_of, ranked, carried, whole, biggest, growth)

    def _polish(self, build, built, hubs_of, ranked, carried, whole, biggest, growth):
        """What is left of the budget goes to small changes of the best plans for all the packages, the changes with the
        fewest expected states first: another order of a queue, one step in the size of the groups, one truck more or less,
        with or without a rule. Nothing before it depends on it, so it can only help."""
        done = set()
        while len(done) < self.POLISHED and self._budget > 0 and not self._late():
            fresh = [plan for plan in built if plan not in done and not built[plan][1]]
            if not fresh:
                return
            top = max(result[0] for result in built.values())
            plan = max(fresh, key=lambda plan: built[plan][0])
            if built[plan][0] < self.CLOSE * top:
                return
            done.add(plan)
            (team, queue, size, hubs, collect, fill), states = plan, built[plan][2]
            more = growth["truck", queue]
            changes = []                                        # (expected states, the new plan)
            if queue:
                for a, b in itertools.combinations(range(len(team)), 2):
                    if len(team) > 8 and b > a + 1:             # a long queue: only neighbors change places
                        continue
                    other = list(team)
                    other[a], other[b] = other[b], other[a]
                    changes.append((1.2 * states, (tuple(other), queue, size, hubs, collect, fill)))
            if size and size != whole:
                changes.append((growth["size", queue] * states, (team, queue, size + 1 if size + 1 < biggest else whole, hubs, collect, fill)))
            if collect:
                changes.append((2 * states, (team, queue, size, hubs, False, fill)))
            if fill:
                changes.append((3 * states, (team, queue, size, hubs, collect, False)))
            for i in ranked:
                if i not in team:
                    changes += [(more * states, (new, queue, size, hubs, collect, fill))
                                for new in ((team + (i,), (i,) + team) if queue else (tuple(sorted(team + (i,))),))]
            if not hubs and len(team) > 1 and hubs_of(team, carried):
                changes.append((states if queue else growth["hubs", False] * states, (team, queue, size, True, collect, fill)))
            self.model.work += self.PUSH_COST * len(changes) * (1 + len(team) / 10)
            for expected, new in sorted(changes, key=lambda change: change[0]):
                if new not in built:
                    build(new, 1.0, expected)

    def choose_next_action(self, state):
        """Return one legal action string. Whatever _decide does, the string returned is legal."""
        try:
            compact = self.model.compact(state)
            action = self._decide(compact, self.game.get_steps_left())
            if action in self.model.legal_actions(compact):
                text = self.model.encode(action)
                if ACTION.fullmatch(text):
                    return text
            reason = f"illegal action {action!r} in {state!r}"
        except Exception as error:
            reason = repr(error)
        self.fallbacks += 1
        self.fallback_reason = reason
        return "RESET"

    def _decide(self, state, steps_left):
        return self.table.action(state, steps_left)
