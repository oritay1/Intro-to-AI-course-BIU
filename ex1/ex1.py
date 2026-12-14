"""
Use of AI

LLM used: Claude by Anthropic (model Claude Opus 5.5), through Claude Code, an AI coding assistant in VS Code.

How it was used:
* Explanations: it explained the assignment, how A* applies to it, and how the starter code works.
* Writing code: it proposed the state representation and wrote all of the code in this file beyond the given
  starter code (path_cost, create_logistics_problem and the empty stubs): the constructor (precomputation on the
  map only), successor() with its pruning rules, goal_test(), and the heuristic h_astar() with its lower bounds.
* Ideas and proofs: it designed the lower bounds of the heuristic and the pruning rules, and wrote the
  admissibility and optimality arguments in the docstrings. Some directions were from an independent Claude Opus 5.5 that ran on the web app.
  The model got continuous updates on the vs code claude progress and gave directions and ideas for optimization (for example caching,
  symmetry breaking, cost partitioning, compressing chains of roads, and counting empty ferry sails) it turned
  them into code and proofs, or showed why they did not apply. I fed the web claude with the updates from vscode-claude manually.
* Testing: it wrote separate test scripts, which are not submitted. The main one computes the true optimal cost
  of every reachable state of thousands of small random problems, and checks that the heuristic never
  overestimates it and that the pruning keeps an optimal plan. Others check that every action is legal under
  ex1_check.World, and measure time. It also ran ex1_check.py on every change.

My part: I used Claude opus 5.5 on the web to directe the work step by step (feeding updates manually to claude web and feeding resopnses back to vscode-claude), chose what to try and what to keep, set the rules for every change
(it needs a proof, it must pass the exhaustive test and ex1_check.py, and a change with no measurable gain is
reverted), and reviewed the explanations and the results.
"""
import heapq
import math

import ex1_check
import search
import utils

id = ["i deleted it so it wont show on github"]

INF = float("inf")
SAIL_COST = 3
FULL_CHECKS = 3000      # see LogisticsProblem.h_astar


class State(tuple):
    """A state (trucks, ferries, packages, flag) whose equality ignores the names of interchangeable objects.
    Used only when the problem has interchangeable objects (see LogisticsProblem._canonical_key).

    Two States are equal when their canonical keys are equal, that is, when one becomes the other by swapping the
    names of interchangeable objects. Such states have the same future (the same plans, up to the names) and the
    same optimal cost, so the search needs to visit only one of them. The trucks, ferries and packages themselves
    keep their real names, so the actions written on the way are always the real ones.

    Item 3 is the flag of rules 11 and 12 (see LogisticsProblem.successor). Item 4 is a small list [key, hash, problem]: the key is computed only when it is first needed (most generated
    states are never compared with another one), and then kept.
    """
    __slots__ = ()

    def __new__(cls, trucks, ferries, packages, flag, problem):
        return tuple.__new__(cls, (trucks, ferries, packages, flag, [None, None, problem]))

    def key(self):
        lazy = self[4]
        if lazy[0] is None:
            lazy[0] = lazy[2]._canonical_key(self[0], self[1], self[2], self[3])
            lazy[1] = hash(lazy[0])
            lazy[2] = None
        return lazy[0]

    def __hash__(self):
        lazy = self[4]
        if lazy[1] is None:
            self.key()
        return lazy[1]

    def __eq__(self, other):
        return type(other) is State and self.key() == other.key()

    def __ne__(self, other):
        return not self == other


class Metric:
    """Lower bounds on the cost of movement between locations, under one way of counting.

    travel[a][b]   the cost for one truck to get from a to b: a DRIVE costs 1, and a crossing on ferry j costs
                   BOARD + SAIL + DISEMBARK = 5. Where the ferry is docked now is ignored, so this never
                   overestimates.
    shared[a][b]   the same, but a crossing on ferry j is charged only 2 + 3 // kmax_j: the BOARD and the
                   DISEMBARK belong to this truck alone, but one SAIL can carry up to kmax_j trucks, so each
                   of them is charged at most a kmax_j-th of it (rounded down). Summed over different trucks,
                   no SAIL is ever counted more than once in total.
    flow[a][b]     the cost of carrying ONE unit of weight from a to b, in units of 1 / flow_unit: an action
                   that can carry at most W weight is charged cost / W per unit of weight it carries.
    aboard_travel[j][p][v], aboard_shared[j][p][v], aboard_flow[j][p][v]
                   the same three, for a truck (or a package inside it) that is aboard ferry j docked at p:
                   it may DISEMBARK here, or SAIL to another port of j first and DISEMBARK there.
    detour[l]      the least extra cost (in shared) of making a truck's route also arrive at l: the smaller of
                   min over u != l of shared[u][l], and min over u, v != l of shared[u][l] + shared[l][v] - shared[u][v].
    empty_detour[l]  what one further arrival at l, by a truck that delivers nothing there, adds to the weight bound
                   (in flow units): if it carries nothing, its last step into l carries no weight, so its cost was not
                   counted (at least a DRIVE, or BOARD + DISEMBARK, plus the SAIL of a one-truck ferry); if it carries
                   packages that only pass through l, each of their routes got longer by at least the same kind of
                   detour as above, in flow (and they weigh at least the lightest package). The smaller of the two.
    Roads and ferries that are counted elsewhere (the bridges, see LogisticsProblem._find_cuts) may be
    made free (cost 0) here, so that nothing is counted twice.
    """

    def __init__(self, travel, shared, flow, aboard_travel, aboard_shared, aboard_flow, detour, empty_detour):
        self.travel = travel
        self.shared = shared
        self.flow = flow
        self.aboard_travel = aboard_travel
        self.aboard_shared = aboard_shared
        self.aboard_flow = aboard_flow
        self.detour = detour
        self.empty_detour = empty_detour


class LogisticsProblem(search.Problem):
    """This class implements a logistics problem.

    State representation
    --------------------
    Trucks, ferries and packages are referred to by their index in the sorted lists of IDs
    (self.truck_ids, self.ferry_ids, self.package_ids). A state is a tuple whose first three items are
    tuples of ints:

        state[0] = trucks,  trucks[i]   = l        if truck i is standing at location l   (l >= 0)
                                        = -(j + 1) if truck i is aboard ferry j           (negative)
        state[1] = ferries, ferries[j]  = p        the port where ferry j is docked
        state[2] = packages, packages[k] = l       if package k is lying at location l    (l >= 0)
                                         = -(i + 1) if package k is inside truck i        (negative)
        state[3] = flag,    -1, or j >= 0 (ferry j is hot), or -2 - i (truck i is committed): see successor,
                            rules 11 and 12. The heuristic ignores it.

    If the problem has interchangeable objects, the state is a State (see there), whose equality ignores the
    names of interchangeable objects; otherwise it is a plain tuple of the four.

    Only things that change are in the state. Everything that never changes (roads, capacities,
    weights, destinations, distances) is kept on self and computed once, here in the constructor.
    Because a package lying at location l is written as l, the goal is simply: packages == self.goals.
    """

    def __init__(self, initial):
        """ Constructor only needs the initial state.
        Don't forget to set the goal or implement the goal test"""
        n = initial["Locations"]
        self.n = n

        # ---------- IDs: index <-> ID ----------
        self.truck_ids = tuple(sorted(initial["Trucks"]))
        self.ferry_ids = tuple(sorted(initial["Ferries"]))
        self.package_ids = tuple(sorted(initial["Packages"]))

        # ---------- static properties, by index ----------
        self.truck_capacity = tuple(initial["Trucks"][t][1] for t in self.truck_ids)
        self.ferry_ports = tuple(tuple(sorted(set(initial["Ferries"][f][1]))) for f in self.ferry_ids)
        self.ferry_capacity = tuple(initial["Ferries"][f][2] for f in self.ferry_ids)
        self.weights = tuple(initial["Packages"][p][1] for p in self.package_ids)
        self.goals = tuple(initial["Packages"][p][2] for p in self.package_ids)
        initial_docks = [initial["Ferries"][f][0] for f in self.ferry_ids]

        # Ferries that can carry a truck, and the ports through which each of them connects locations
        # (its served ports, plus the port it starts at, to be safe if that one is not among them).
        self.usable_ferries = tuple(j for j, cap in enumerate(self.ferry_capacity) if cap > 0)
        self.ferry_links = tuple(tuple(sorted(set(ports) | {dock}))
                                 for ports, dock in zip(self.ferry_ports, initial_docks))
        self.ports = set(initial["Ports"]) | {p for ports in self.ferry_links for p in ports}

        # ---------- road map: neighbors[l] = locations one road away from l ----------
        neighbors = [set() for _ in range(n)]
        for a, b in initial["Roads"]:
            if a != b:
                neighbors[a].add(b)
                neighbors[b].add(a)
        self.neighbors = tuple(tuple(sorted(s)) for s in neighbors)

        # ---------- components: parts of the map that no truck can ever get between ----------
        self.component = [-1] * n
        self.num_components = 0
        for l in range(n):
            if self.component[l] < 0:
                for v in self._component(l):
                    self.component[v] = self.num_components
                self.num_components += 1

        # ---------- can_carry[k]: the trucks that are big enough for package k ----------
        self.can_carry = tuple(tuple(i for i, cap in enumerate(self.truck_capacity) if cap >= w)
                               for w in self.weights)

        # ---------- interchangeable objects ----------
        # Packages with the same weight and destination, trucks with the same capacity, and ferries with the same
        # ports and capacity, differ only by their names.
        self.package_class = self._classes([(w, g) for w, g in zip(self.weights, self.goals)])
        self.truck_class = self._classes(self.truck_capacity)
        self.ferry_class = self._classes(list(zip(self.ferry_ports, self.ferry_capacity)))
        self.symmetric = any(len(set(classes)) < len(classes)
                             for classes in (self.package_class, self.truck_class, self.ferry_class))

        # ---------- how much weight one movement action can carry (for Metric.flow and the cuts) ----------
        # A truck always carries some set of packages that fits in it, so the most it can ever carry is the
        # heaviest such set: its effective capacity (for example 2, not 3, if every package weighs 2).
        self.effective_capacity = tuple(self._max_subset_sum(self.weights, cap) for cap in self.truck_capacity)
        caps = sorted(self.effective_capacity, reverse=True)
        self.max_truck = max(caps + [1])                            # one DRIVE / BOARD / DISEMBARK
        # one SAIL of ferry j: its kmax biggest trucks, and never more than all the packages together
        sail_weight = [min(sum(caps[:k]), sum(self.weights)) for k in self.ferry_capacity]
        unit = self.max_truck
        for w in sail_weight:
            if w > 0:
                unit = unit * w // math.gcd(unit, w)                # a common multiple, to keep flow in integers
        self.flow_unit = unit
        self.flow_drive = unit // self.max_truck
        self.flow_sail = tuple(SAIL_COST * unit // w if w > 0 else 0 for w in sail_weight)
        self.sail_share = tuple(SAIL_COST // k if k > 0 else 0 for k in self.ferry_capacity)

        # ---------- bridges (cuts), and the lower bounds on movement ----------
        self.cuts = self._find_cuts()
        self.full = self._metric(set(), set())
        bridge_roads = {frozenset(road) for _, j, road, _ in self.cuts if j < 0}
        self.bridge_ferries = {j for _, j, _, _ in self.cuts if j >= 0}
        all_roads = {frozenset((a, b)) for a in range(n) for b in self.neighbors[a]}
        # rest: the same bounds, but only for movement that is not on a bridge (bridges are counted by the cuts).
        # If every road and every ferry is a bridge, nothing is left to count.
        rest_is_empty = bridge_roads == all_roads and self.bridge_ferries == set(self.usable_ferries)
        self.rest = self._metric(bridge_roads, self.bridge_ferries) if self.cuts and not rest_is_empty else None
        self.ferry_index = {f: j for j, f in enumerate(self.ferry_ids)}

        # ---------- islands and crossing ferries, for _island_bound ----------
        # island[l]: the part of the map a truck can get around in from l on roads and bridge ferries only. The
        # crossing ferries are the other ferries (not bridges) that serve ports on two or more islands.
        self.island = self._islands()
        self.crossing_ferries = {j for j in self.usable_ferries if j not in self.bridge_ferries
                                 and len({self.island[p] for p in self.ferry_links[j]}) > 1}
        self.crossing_kmax = [0] * self.num_components          # the largest capacity of a crossing ferry
        for j in self.crossing_ferries:
            c = self.component[self.ferry_links[j][0]]
            self.crossing_kmax[c] = max(self.crossing_kmax[c], self.ferry_capacity[j])
        self.island_component = {self.island[l]: self.component[l] for l in range(n)}

        # ---------- corridor cells, for rule 10 in successor() ----------
        # A location with exactly two roads that is not a port, where no truck and no package starts, and that is no
        # package's destination.
        special = self.ports | set(self.goals) | {initial["Trucks"][t][0] for t in self.truck_ids} | \
            {initial["Packages"][p][0] for p in self.package_ids}
        self.corridor = tuple(len(self.neighbors[l]) == 2 and l not in special for l in range(n))
        self.has_corridors = any(self.corridor)

        # ---------- dead sides, for the pruning in successor() ----------
        # dead_side[(u, v)]: the side of the road bridge u-v that contains v, if that side has no port.
        self.dead_side = {}
        # dead_ferry[j]: [(p, B)] for a ferry bridge j with exactly one port p on one side, and the other side B
        # has no port of any other ferry.
        self.dead_ferry = {}
        for side, j, road, _ in self.cuts:
            if j < 0:
                a, b = road
                for u, v, s in ((a, b, side[b]), (b, a, side[a])):
                    locations = frozenset(l for l in range(n) if side[l] == s)
                    if not locations & self.ports:
                        self.dead_side[(u, v)] = locations
            else:
                for s in (0, 1):
                    near = [p for p in self.ferry_links[j] if side[p] == s]
                    far = frozenset(l for l in range(n) if side[l] == 1 - s)
                    others = {p for i, ports in enumerate(self.ferry_links) if i != j for p in ports}
                    if len(near) == 1 and not far & others:
                        self.dead_ferry.setdefault(j, []).append((near[0], far))

        self._h_cache = {}                      # state -> h_astar value, so that it is computed once per state
        self._full_checks = 0                   # see h_astar: how many states computed both movement bounds,
        self._full_wins = 0                     # and in how many of them the full one was the larger
        self._make = self._make_symmetric if self.symmetric else self._make_plain

        # ---------- the initial state ----------
        trucks = tuple(initial["Trucks"][t][0] for t in self.truck_ids)
        ferries = tuple(initial_docks)
        packages = tuple(initial["Packages"][p][0] for p in self.package_ids)
        search.Problem.__init__(self, self._make(trucks, ferries, packages))

    # ------------------------------------------------------------------------------------------------
    # Constructor helpers
    # ------------------------------------------------------------------------------------------------

    @staticmethod
    def _max_subset_sum(weights, cap):
        """The heaviest total weight of a set of packages that is at most cap (bit s of reachable is set when
        some set of packages weighs exactly s)."""
        reachable = 1
        mask = (1 << (cap + 1)) - 1
        for w in weights:
            reachable = (reachable | (reachable << w)) & mask
        return reachable.bit_length() - 1

    @staticmethod
    def _classes(keys):
        """Gives equal keys the same small integer."""
        ids = {}
        return tuple(ids.setdefault(key, len(ids)) for key in keys)

    @staticmethod
    def _all_pairs_shortest_paths(n, edges):
        """Dijkstra from every location. edges[a] = [(b, cost), ...]. Returns a tuple of tuples, INF = unreachable."""
        dist = []
        for source in range(n):
            d = [INF] * n
            d[source] = 0
            heap = [(0, source)]
            while heap:
                du, u = heapq.heappop(heap)
                if du > d[u]:
                    continue
                for v, cost in edges[u]:
                    if du + cost < d[v]:
                        d[v] = du + cost
                        heapq.heappush(heap, (d[v], v))
            dist.append(tuple(d))
        return tuple(dist)

    def _component(self, start, skip_road=None, skip_ferry=None):
        """The locations a truck could reach from start (roads and ferries), without one road or one ferry."""
        ferries_at = {}
        for j in self.usable_ferries:
            if j != skip_ferry:
                for p in self.ferry_links[j]:
                    ferries_at.setdefault(p, []).append(j)
        seen, stack = {start}, [start]
        while stack:
            u = stack.pop()
            reachable = [v for v in self.neighbors[u] if {u, v} != skip_road]
            for j in ferries_at.get(u, ()):
                reachable.extend(self.ferry_links[j])
            for v in reachable:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return seen

    def _islands(self):
        """A number for each location: locations get the same number when a truck can get between them on roads
        and bridge ferries only (see _find_cuts and self.bridge_ferries)."""
        links = [list(self.neighbors[l]) for l in range(self.n)]
        for j in self.bridge_ferries:
            ports = self.ferry_links[j]
            for p in ports:
                links[p].extend(q for q in ports if q != p)
        island = [-1] * self.n
        count = 0
        for l in range(self.n):
            if island[l] < 0:
                island[l] = count
                stack = [l]
                while stack:
                    u = stack.pop()
                    for v in links[u]:
                        if island[v] < 0:
                            island[v] = count
                            stack.append(v)
                count += 1
        return tuple(island)

    def _find_cuts(self):
        """The bridges of the map: a road, or a ferry, whose removal splits the locations it connects into two
        sides. Returns a list of (side, j, road, c): side[l] is 0 or 1 for the locations on the two sides (-1 for
        the locations of other components); j is the ferry index, or -1 for a road; road is (a, b) or None; c is
        the component the bridge is in."""
        n = self.n
        cuts = []
        for a in range(n):
            for b in self.neighbors[a]:
                if a < b:
                    side_a = self._component(a, skip_road={a, b})
                    if b not in side_a:
                        side_b = self._component(b, skip_road={a, b})
                        side = tuple(0 if l in side_a else 1 if l in side_b else -1 for l in range(n))
                        cuts.append((side, -1, (a, b), self.component[a]))
        for j in self.usable_ferries:
            groups = []
            for p in self.ferry_links[j]:
                if not any(p in g for g in groups):
                    groups.append(self._component(p, skip_ferry=j))
            if len(groups) == 2:
                side = tuple(0 if l in groups[0] else 1 if l in groups[1] else -1 for l in range(n))
                cuts.append((side, j, None, self.component[self.ferry_links[j][0]]))
        return cuts

    def _metric(self, free_roads, free_ferries):
        """Builds a Metric. The roads in free_roads (as frozensets) and the ferries in free_ferries cost 0."""
        n = self.n

        def shortest(drive, crossing):
            edges = [[(b, 0 if frozenset((a, b)) in free_roads else drive) for b in self.neighbors[a]]
                     for a in range(n)]
            for j in self.usable_ferries:
                cost = 0 if j in free_ferries else crossing(j)
                ports = self.ferry_links[j]
                for p in ports:
                    edges[p].extend((q, cost) for q in ports if q != p)
            return self._all_pairs_shortest_paths(n, edges)

        def aboard(dist, disembark, sail):
            tables = []
            for j, ports in enumerate(self.ferry_links):
                leave, move = (0, 0) if j in free_ferries else (disembark, sail(j))
                tables.append({p: tuple(min([leave + dist[p][v]] + [move + leave + dist[q][v] for q in ports if q != p])
                                        for v in range(n))
                               for p in ports})
            return tables

        def detours(dist):
            result = []
            for l in range(n):
                others = [u for u in range(n) if u != l and dist[u][l] < INF]
                best = min((dist[u][l] for u in others), default=0)
                for u in others:
                    if best == 0:
                        break
                    du, row = dist[u][l], dist[u]
                    for v in others:
                        if du + dist[l][v] - row[v] < best:
                            best = du + dist[l][v] - row[v]
                result.append(best)
            return tuple(result)

        def empty_arrivals():
            # the cheapest last step into l of a truck that carries nothing: a DRIVE (1), or a ferry crossing
            # (BOARD + DISEMBARK, and the whole SAIL if the ferry takes one truck only)
            result = []
            for l in range(n):
                best = min((0 if frozenset((l, m)) in free_roads else 1 for m in self.neighbors[l]), default=INF)
                for j in self.usable_ferries:
                    if l in self.ferry_links[j]:
                        best = min(best, 0 if j in free_ferries else
                                   2 + (SAIL_COST if self.ferry_capacity[j] == 1 else 0))
                result.append(best)
            return tuple(result)

        travel = shortest(1, lambda j: 1 + SAIL_COST + 1)
        shared = shortest(1, lambda j: 2 + self.sail_share[j])
        flow = shortest(self.flow_drive, lambda j: 2 * self.flow_drive + self.flow_sail[j])
        # empty_detour[l]: what a further arrival at l adds to the weight bound (in flow units), see _movement_bound
        lightest = min(self.weights, default=0)
        flow_detour = detours(flow)
        empty_detour = tuple(min(e * self.flow_unit, lightest * d) for e, d in zip(empty_arrivals(), flow_detour))
        return Metric(travel, shared, flow,
                      aboard(travel, 1, lambda j: SAIL_COST),
                      aboard(shared, 1, lambda j: self.sail_share[j]),
                      aboard(flow, self.flow_drive, lambda j: self.flow_sail[j]),
                      detours(shared), empty_detour)

    # ------------------------------------------------------------------------------------------------
    # States
    # ------------------------------------------------------------------------------------------------

    @staticmethod
    def _make_plain(trucks, ferries, packages, flag=-1):
        return trucks, ferries, packages, flag

    def _make_symmetric(self, trucks, ferries, packages, flag=-1):
        return State(trucks, ferries, packages, flag, self)

    def _canonical_key(self, trucks, ferries, packages, flag=-1):
        """Describes the state without the names of the objects, only their classes:
            the standing trucks: (location, truck class, classes of the packages inside), sorted;
            the ferries: (ferry class, port, the trucks aboard as (truck class, classes of the packages inside)), sorted;
            the lying packages: (package class, location), sorted;
            the flag (rules 11 and 12): the description of the hot ferry or of the committed truck, or None.
        Two states have the same key exactly when swapping the names of objects of the same class turns one into
        the other (match the standing trucks, the ferries, the trucks aboard each ferry and the lying packages by
        their descriptions, and the packages inside each truck by class). The flag is described the same way, so
        it names the same object after the swap."""
        contents = [[] for _ in trucks]
        lying = []
        package_class = self.package_class
        for k, pos in enumerate(packages):
            if pos < 0:
                contents[-pos - 1].append(package_class[k])
            else:
                lying.append((package_class[k], pos))
        standing = []
        aboard = [[] for _ in ferries]
        for i, pos in enumerate(trucks):
            description = (self.truck_class[i], tuple(sorted(contents[i])))
            if pos >= 0:
                standing.append((pos, description))
            else:
                aboard[-pos - 1].append(description)
        ferry_descriptions = sorted((self.ferry_class[j], port, tuple(sorted(aboard[j])))
                                    for j, port in enumerate(ferries))
        if flag >= 0:
            mark = (1, self.ferry_class[flag], ferries[flag], tuple(sorted(aboard[flag])))
        elif flag <= -2:
            i = -2 - flag
            mark = (2, trucks[i], self.truck_class[i], tuple(sorted(contents[i])))
        else:
            mark = None
        return tuple(sorted(standing)), tuple(ferry_descriptions), tuple(sorted(lying)), mark

    # ------------------------------------------------------------------------------------------------
    # Search interface
    # ------------------------------------------------------------------------------------------------

    def path_cost(self, c, state1, action, state2):
        """ Do not change this. Returns the cost of reaching state2 from state1 via action,
        given cost c to reach state1: SAIL costs 3, every other action costs 1"""
        return c + (3 if action.startswith("SAIL") else 1)

    def successor(self, state):
        """ Generates the successor states returns [(action, achieved_states, ...)]

        Only legal actions are generated. Some actions are pruned. From every state, what is left always
        contains the first action of some optimal plan, so following it again and again reaches the goal at
        the optimal cost:

        1. A package lying at its destination is never loaded again. Proof: take any plan that loads it,
           and delete every later action on that package. The rest is still legal (the package only took
           room in a truck, it never made another action possible), the package stays at its destination,
           and the plan got cheaper. So no optimal plan loads it.

        2. If a package is inside a truck that stands at the package's destination, unloading it is
           returned as the only successor. Proof: take any optimal plan P from this state. The plan
           "UNLOAD now, then P without the actions on that package" is legal for the same reason as in 1,
           and costs at most as much, because P must contain at least one action on that package (it has
           to leave the truck). So this unload starts an optimal plan.

        3. A ferry that cannot carry any truck never sails. Deleting its sails from a plan changes nothing else.

        4. Symmetry. Two packages with the same weight and destination at the same place, two empty trucks
           with the same capacity at the same place, and two empty ferries with the same ports and capacity
           at the same port, are interchangeable: swapping their names in a plan gives a legal plan of the
           same cost. So whatever an optimal plan does first with one of them, some optimal plan does with
           the one of the smallest index, and only that one is offered.

        5. Dead sides. Let u-v be a road bridge (removing it splits the map), and B the side that contains v.
           If B has no port, no truck, no package lying in it and no destination of an undelivered package,
           a truck never drives from u into B. Proof: in any plan that does, replace every location of B by u.
           Every drive inside B and across u-v disappears, nothing else changes (B has no port, so no ferry
           action happens in B), and the plan got cheaper. So no optimal plan does it.

        6. Dead ferries. Let ferry j be a bridge with exactly one port p on one side, docked at p now, and let
           B be the other side. If no other ferry has a port in B, and B has no truck, no package lying in it
           and no destination of an undelivered package, ferry j neither sails nor takes trucks. Proof: in a
           plan that sails it, replace every location of B by p (also as the position of ferry j). Every sail
           of j now goes from p to p and disappears, every drive inside B disappears, the rest stays legal, and
           the plan got cheaper. A truck that boards j could then only get off at p again, which is a waste.

        7. Components. Trucks, ferries and packages in different components (parts of the map no truck can get
           between) never affect each other, so any plan can be reordered to finish the first component that
           still has an undelivered package before acting anywhere else, at the same cost. So only the actions
           in that component are offered.

        8. Empty sails. An empty ferry sails only to a port where some truck is standing. Proof: in an optimal
           plan, after an empty ferry sails from p to q, its next action is a truck boarding it at q (two empty
           sails in a row can be replaced by one, or by none if they come back to p, and an empty sail at the very
           end is a waste). Postpone the empty sail to just before that boarding: nothing in between uses this
           ferry, so the plan stays legal at the same cost, and now the truck that boards stands at q already
           when the ferry sails. So some optimal plan does only such empty sails.

        9. Full ferries. While a ferry is full, only its own actions are offered: sailing it, or a truck getting
           off it. Proof: take an optimal plan from the start (where every ferry is empty). Every truck that boards
           also gets off later (otherwise its boarding would be a waste). Look at a time when ferry f is full: it
           began with a truck boarding f, and ends with a truck getting off f; in between, f can only sail. The
           boarding can be postponed to just before f's next action (that truck only waited aboard, and nobody else
           could board a full ferry), and each later sail and the getting off can be moved to just after f's
           previous action (nothing else depends on where f and the trucks aboard it are). Doing this for every
           such time (moving actions of one ferry never splits a block of another), we get an optimal plan in which
           every time a ferry is full, the next actions are its own. Rules 2, 4 and 7 keep this property (they
           remove package actions, rename objects, or reorder whole components).

        10. Corridors. A corridor cell is a location with exactly two roads that is not a port, where no truck and
           no package starts, and that is no package's destination. While a truck stands in a corridor cell, only
           its drives are offered. Proof: take an optimal plan from the start, and a corridor: a longest path
           x1 - ... - xm of corridor cells, with U next to x1 and V next to xm (U and V are not corridor cells; maybe
           U = V). Of its m + 1 roads (U-x1, ..., xm-V), let e be one that the plan drives along the fewest times,
           c times; every road of the corridor is driven along at least c times, so the plan has at least (m + 1) * c
           drives in it. Now put everything that is on U's side of e at U, and everything on V's side at V (trucks,
           and packages lying there). A drive that does not cross e goes from a place to itself and is deleted; a
           drive across e becomes a drive through the whole corridor, U, x1, ..., xm, V (or back), m + 1 drives in a
           row (or nothing, if U = V). A load or unload in the corridor now happens at U or V, where both the truck
           and the package now are, and every truck carries the same packages as before at every moment; nothing
           else changes (corridor cells are not ports), nor do the start and the goal (nothing starts in a corridor,
           and no destination is there). So the plan is still legal, and it has at most (m + 1) * c drives in the
           corridor: it is optimal too. After doing this for every corridor, every truck that enters a corridor cell
           drives right through it, with no other action in between. Rule 9's reordering keeps this: it moves only
           ferry actions, to next to other actions of the same ferry, and no ferry acts while a truck is in a
           corridor. So do rules 2, 4, 7 and 8: rule 2 never applies while a truck stands in a corridor cell (the
           truck drove in when rule 2 did not apply, and since then only its drives happened, which do not change
           that), and the empty sail of rule 8 is moved to just before a boarding, when no truck is in a corridor.
           Rules 9 and 10 never apply together either: a ferry becomes full by a boarding, which rule 10 does not
           allow, and rule 9 does not allow a drive into a corridor.

        Rules 11-13 use a flag, the fourth item of every state: -1 (none), j >= 0 (ferry j is "hot"), or -2 - i
        (truck i is "committed"). The flag records something about the action that led to the state, so states that
        differ only in the flag are different states for the search; h_astar ignores it (see the end).

        11. Hot ferry. After a BOARD onto ferry f or a SAIL of f, the flag is f, and only f's actions are offered:
           BOARD onto f, SAIL of f, DISEMBARK from f.
        12. Committed truck. After a DRIVE of truck T into a location that no ferry serves, the flag is T, and only
           T's actions are offered (DRIVE, LOAD, UNLOAD), or those of a truck interchangeable with T by rule 4.
        13. An empty ferry does not sail to a port where an interchangeable empty ferry is docked.

        Proof of 11-13. (a) Commuting. An action depends only on its objects (its truck, ferry, package) and changes
        only them: a truck's load changes only by its own LOAD and UNLOAD, a ferry's number of trucks only by BOARDs
        onto it and DISEMBARKs from it, and a truck aboard a ferry can do nothing but DISEMBARK from it. So two
        adjacent actions with no common object can be swapped: both stay legal and the state after both is the same.
        So can two adjacent BOARDs onto the same ferry (the number aboard after both is the same).
        (b) Postponing. In an optimal plan, after a BOARD onto f or a SAIL of f there is another action of f (if not,
        delete the last one: the plan gets cheaper), and after a DRIVE of T another action of T. Such an action can
        be postponed to just before the next action of its object (f, or T): the actions it jumps over have no common
        object with it (a truck that just boarded can act again only by a DISEMBARK, which is an action of f; the
        trucks aboard a sailing ferry cannot act at all), so by (a) the plan stays legal and costs the same.
        (c) The tidy plan. Go over the plan from the last action to the first, and postpone every BOARD, every SAIL,
        and every DRIVE into a location no ferry serves, as in (b). The suffix already handled stays tidy: let Y be the
        action just before the place where an action of object o is put, and X the action just after it (the next
        action of o). If Y is a BOARD or SAIL of a ferry g, X is an action of g, and X is an action of o, so g = o; but
        then Y is an action of o between the moved action and X, which is not possible. If Y is a DRIVE of a truck T'
        into a location no ferry serves, X is an action of T' (DRIVE, LOAD or UNLOAD, since there is no port there):
        then o = T' (only drives of T' are postponed to before an action of T'), and again Y would be an action of o
        before X. A postponed drive may land just before another drive of the same truck; that only makes its drives
        contiguous. So in the result every BOARD and SAIL of f is followed at once by an action of f (rule 11), and
        every drive into a location no ferry serves at once by an action of its truck (rule 12).
        Why not at ports: two trucks that drive to the same port and board one ferry together, or a truck that
        drives to a port to meet a ferry that brings another truck, need both a DRIVE and a BOARD or SAIL of the
        ferry to be just before the same BOARD, which is not possible. Away from ports, the next action of the truck
        is a DRIVE, LOAD or UNLOAD, and no postponed action of another object wants to be just before it.
        (d) Rule 13. Say an empty SAIL of f to q, where an interchangeable empty ferry g is docked, stays in the tidy
        plan. Right after it f and g are interchangeable, so swap their names in the rest of the plan; then postpone
        the SAIL of f to just before the next action of f (as in (b)). If that is another empty SAIL of f, the two
        become one (or none), and the plan got cheaper, which is not possible; if f has no next action, deleting the
        SAIL makes the plan cheaper, also not possible; otherwise the SAIL moved later. The plan is finite, so this
        ends, with no such sail. So rule 13 removes no action of the tidy plan. (Without rule 13 such a sail would
        lead to a state where rule 4 offers only g and rule 11 only f: a state with no action, which is harmless,
        since no tidy plan passes through it, but a waste of time.)
        (e) The other rules. Start from the plan that the proofs of rules 1-10 give and make it tidy. A moved action
        is put just before the next action of its own object, so: actions move only inside the block of their
        component (rule 7); a moved action is never put just before an UNLOAD of another truck, so the unload of rule 2
        still comes at once; nothing is put inside a drive through a corridor (all actions there are drives of the
        truck in the corridor, so only its own drives can be put there, and corridor cells are not ports), so rule 10
        still holds; the empty sail of rule 8 is already just before its boarding and stays there, with the truck
        standing at the port; and rule 9 follows from rule 11 (a ferry becomes full by a BOARD, after which only its
        actions come until it is not full). Rules 1, 3, 5 and 6 remove only actions that are in no optimal plan.
        Last, rename interchangeable objects as in rule 4; renaming keeps all of the above, and rule 12 accepts a truck
        interchangeable with the committed one.

        Rules 1, 3, 5 and 6 only remove actions that start no optimal plan. Rules 2, 4, 7 and 8 keep one that does
        (the reordering of 7 and the renaming of 4 do not change which component an object is in). Rules 9-13
        keep one optimal plan from the start, which is what A* needs: the pruned search space still contains a plan
        of the optimal cost, and the heuristic stays admissible, because it ignores the flag and the flag only removes
        actions: h(s, flag) = h(s) <= h*(s) <= h*(s, flag).
        """
        trucks, ferries, packages, flag = state[0], state[1], state[2], state[3]
        goals = self.goals
        truck_ids, package_ids, ferry_ids = self.truck_ids, self.package_ids, self.ferry_ids
        make = self._make
        ports = self.ports
        hot = flag if flag >= 0 else -1                 # rule 11: only this ferry's actions
        commit = -2 - flag if flag <= -2 else -1        # rule 12: only this truck's actions

        # Rule 2: a package inside a truck standing at the package's destination -> unload it, nothing else.
        # (trucks[i] == goal >= 0 also means that the truck is standing, not aboard a ferry.)
        for k, pos in enumerate(packages):
            if pos < 0 and trucks[-pos - 1] == goals[k]:
                new_packages = packages[:k] + (goals[k],) + packages[k + 1:]
                return [(f"UNLOAD{{{package_ids[k]},{truck_ids[-pos - 1]}}}", make(trucks, ferries, new_packages))]

        # Rule 10: a truck standing in a corridor cell -> only its drives (except into a dead side, rule 5)
        if self.has_corridors:
            for i, loc in enumerate(trucks):
                if loc >= 0 and self.corridor[loc]:
                    children = []
                    for target in self.neighbors[loc]:
                        side = self.dead_side.get((loc, target))
                        if side is not None and side.isdisjoint(self._busy_locations(trucks, packages)):
                            continue
                        new_trucks = trucks[:i] + (target,) + trucks[i + 1:]
                        children.append((f"DRIVE{{{truck_ids[i]},{loc},{target}}}",
                                         make(new_trucks, ferries, packages, -1 if target in ports else -2 - i)))
                    return children

        # One pass over the packages: what each truck carries, and which packages lie where.
        load = [0] * len(trucks)                # total weight inside each truck
        contents = [[] for _ in trucks]         # contents[i] = packages inside truck i
        ground = {}                             # location -> packages lying there, not at their destination
        active = self.num_components            # rule 7: the first component with an undelivered package
        for k, pos in enumerate(packages):
            if pos < 0:
                load[-pos - 1] += self.weights[k]
                contents[-pos - 1].append(k)
            elif pos != goals[k]:               # Rule 1: a package at its destination is not offered for loading
                ground.setdefault(pos, []).append(k)
            if pos != goals[k]:
                active = min(active, self.component[goals[k]])
        component = self.component

        aboard = [0] * len(ferries)             # number of trucks aboard each ferry
        for pos in trucks:
            if pos < 0:
                aboard[-pos - 1] += 1

        busy = None                             # for rules 5 and 6, computed only if needed

        # Rules 3, 4, 6 and 7 for ferries: which ferries may act
        ferry_acts = [False] * len(ferries)
        seen = set()
        for j, port in enumerate(ferries):
            if self.ferry_capacity[j] <= 0 or component[port] != active:
                continue
            if aboard[j] == 0:
                key = (self.ferry_class[j], port)
                if key in seen:
                    continue
                seen.add(key)
            dead = False
            for p, far in self.dead_ferry.get(j, ()):
                if port == p:
                    if busy is None:
                        busy = self._busy_locations(trucks, packages)
                    if far.isdisjoint(busy):
                        dead = True
            ferry_acts[j] = not dead

        seen_trucks = set()
        children = []

        # Rule 9: a full ferry -> only its sails and the disembarks from it
        full = next((j for j, port in enumerate(ferries)
                     if 0 < self.ferry_capacity[j] == aboard[j] and component[port] == active), None)
        if full is not None:
            for i, loc in enumerate(trucks):
                if loc == -full - 1:
                    if not contents[i]:         # rule 4: of interchangeable empty trucks aboard, only the first
                        if self.truck_capacity[i] in seen_trucks:
                            continue
                        seen_trucks.add(self.truck_capacity[i])
                    new_trucks = trucks[:i] + (ferries[full],) + trucks[i + 1:]
                    children.append((f"DISEMBARK{{{truck_ids[i]},{ferry_ids[full]}}}",
                                     make(new_trucks, ferries, packages)))
            if ferry_acts[full]:
                for target in self.ferry_ports[full]:
                    if target != ferries[full]:
                        new_ferries = ferries[:full] + (target,) + ferries[full + 1:]
                        children.append((f"SAIL{{{ferry_ids[full]},{ferries[full]},{target}}}",
                                         make(trucks, new_ferries, packages, full)))
            return children

        if commit >= 0:                         # rule 12: truck commit, or one interchangeable with it (rule 4)
            twin_key = (self.truck_capacity[commit], trucks[commit]) if not contents[commit] else None
        for i, loc in enumerate(trucks):
            t = truck_ids[i]
            if component[loc if loc >= 0 else ferries[-loc - 1]] != active:     # rule 7
                continue
            if commit >= 0 and i != commit and (twin_key is None or contents[i]
                                                or (self.truck_capacity[i], loc) != twin_key):
                continue
            if hot >= 0 and loc != -hot - 1 and loc != ferries[hot]:           # rule 11
                continue

            # Rule 4 for trucks: of interchangeable empty trucks, only the first one acts
            if not contents[i]:
                key = (self.truck_capacity[i], loc)
                if key in seen_trucks:
                    continue
                seen_trucks.add(key)

            if loc < 0:                         # aboard ferry j: the only thing it can do is DISEMBARK
                j = -loc - 1
                new_trucks = trucks[:i] + (ferries[j],) + trucks[i + 1:]
                children.append((f"DISEMBARK{{{t},{ferry_ids[j]}}}", make(new_trucks, ferries, packages)))
                continue

            # BOARD every ferry docked here that has room (rule 11: only the hot ferry, if there is one)
            for j, port in enumerate(ferries):
                if port == loc and ferry_acts[j] and aboard[j] < self.ferry_capacity[j] and (hot < 0 or j == hot):
                    new_trucks = trucks[:i] + (-j - 1,) + trucks[i + 1:]
                    children.append((f"BOARD{{{t},{ferry_ids[j]}}}", make(new_trucks, ferries, packages, j)))
            if hot >= 0:                        # rule 11: a truck at the hot ferry's port may only board it
                continue

            # DRIVE along every road from here, except into a dead side (rule 5)
            for target in self.neighbors[loc]:
                side = self.dead_side.get((loc, target))
                if side is not None:
                    if busy is None:
                        busy = self._busy_locations(trucks, packages)
                    if side.isdisjoint(busy):
                        continue
                new_trucks = trucks[:i] + (target,) + trucks[i + 1:]
                children.append((f"DRIVE{{{t},{loc},{target}}}",
                                 make(new_trucks, ferries, packages, -1 if target in ports else -2 - i)))

            # LOAD every package lying here that still fits (one of each interchangeable group, rule 4)
            free = self.truck_capacity[i] - load[i]
            seen = set()
            for k in ground.get(loc, ()):
                if self.package_class[k] in seen:
                    continue
                seen.add(self.package_class[k])
                if self.weights[k] <= free:
                    new_packages = packages[:k] + (-i - 1,) + packages[k + 1:]
                    children.append((f"LOAD{{{package_ids[k]},{t}}}", make(trucks, ferries, new_packages)))

            # UNLOAD every package inside (here it is never at its destination, because of rule 2)
            seen = set()
            for k in contents[i]:
                if self.package_class[k] in seen:
                    continue
                seen.add(self.package_class[k])
                new_packages = packages[:k] + (loc,) + packages[k + 1:]
                children.append((f"UNLOAD{{{package_ids[k]},{t}}}", make(trucks, ferries, new_packages)))


        # SAIL every ferry to every other port it serves (the trucks aboard move with it automatically,
        # because a truck aboard is written as the ferry, not as a location). Rule 8: an empty ferry sails only
        # to a port where some truck is standing.
        if commit >= 0:                         # rule 12: no sails while a truck is committed
            return children
        standing = {pos for pos in trucks if pos >= 0}
        for j, port in enumerate(ferries):
            if not ferry_acts[j] or (hot >= 0 and j != hot):
                continue
            f = ferry_ids[j]
            if aboard[j] == 0:                  # rule 13: not to a port where an interchangeable empty ferry is
                twins = {ferries[g] for g in range(len(ferries))
                         if g != j and aboard[g] == 0 and self.ferry_class[g] == self.ferry_class[j]}
            for target in self.ferry_ports[j]:
                if target != port and (aboard[j] > 0 or (target in standing and target not in twins)):
                    new_ferries = ferries[:j] + (target,) + ferries[j + 1:]
                    children.append((f"SAIL{{{f},{port},{target}}}", make(trucks, new_ferries, packages, j)))

        return children

    def _busy_locations(self, trucks, packages):
        """Locations where a truck stands, where a package lies, or that an undelivered package must reach."""
        busy = {pos for pos in trucks if pos >= 0}
        for k, pos in enumerate(packages):
            if pos >= 0:
                busy.add(pos)
            if pos != self.goals[k]:
                busy.add(self.goals[k])
        return busy

    def goal_test(self, state):
        """ given a state, checks if this is the goal state, compares to the created goal state returns True/False"""
        # A package lying at location l is written as l, and a package inside a truck is negative,
        # so "every package lies at its destination" is exactly: packages == goals.
        return state[2] == self.goals

    def h_astar(self, node):
        """ This is the heuristic. It gets a node (not a state)
        and returns a goal distance estimate

        Every action is either a HANDLING action (LOAD, UNLOAD) or a MOVEMENT action (DRIVE, BOARD, SAIL,
        DISEMBARK). We bound each kind from below separately and add the two bounds. This is admissible
        because no action is of both kinds, so no action is counted twice.

        handling: a package lying away from its destination needs at least a LOAD and an UNLOAD (2); a package
                  inside a truck needs at least an UNLOAD (1). Each such action moves one package only, so these
                  can be summed over the packages.

        movement: the movement actions of different components are different actions, so we bound each
        component separately and add. In a component, the largest of these lower bounds:
          1. _movement_bound with the full metric (see there).
          2. Split the movement actions into disjoint groups: the drives across each road bridge, the actions
             (BOARD, SAIL, DISEMBARK) of each ferry that is a bridge, and all the rest. _cuts_bound bounds each
             bridge group. The rest gets the larger of _movement_bound with the "rest" metric (where the bridges
             are free) and _island_bound (which counts only actions of the crossing ferries, and those are not
             bridges, so they belong to the rest). No action is in two groups, so the sum is a lower bound.
             _cuts_bound also gives a lower bound on the extra handling of packages that must change trucks
             (beyond the handling counted above), which can be added here: those are LOAD and UNLOAD actions,
             counted nowhere else.
          3. If the map has no bridges: _island_bound alone (it counts only some of the movement actions).

        Each of these is a lower bound by itself, so leaving one out only makes the value smaller, never
        too big. When the map has bridges, the first FULL_CHECKS states compute both 1 and 2; if 1 was the
        larger in at most 5% of them, it is not computed any more, to save time.

        The value depends only on where things are and on their classes, never on their names, so states that
        are equal as States (see there) get the same value.

        Speed: the value of each state is computed once and kept, with its parts (see _evaluate). A child made by
        sailing an empty ferry reuses the parts of its parent's value that such a sail cannot change, and computes
        again the ones that depend on where that ferry is docked (see _after_empty_sail).
        """
        state = node.state[:3]                  # (trucks, ferries, packages) without the flag, which h ignores
        entry = self._h_cache.get(state)        # the same state is often generated many times
        if entry is None:
            entry = self._after_empty_sail(node, state) or self._evaluate(state)
            self._h_cache[state] = entry
        return entry[0]

    def _evaluate(self, state):
        """Computes h_astar for a state. Returns (h, handling, full, rest): the value, the handling part, and the
        movement bounds of _movement_bound for each component, with the full metric (None if not computed) and
        with the rest metric (None if the map has no bridges)."""
        handling = 0
        for k, pos in enumerate(state[2]):
            if pos != self.goals[k]:
                handling += 2 if pos >= 0 else 1
        if handling == 0:
            return 0, 0, None, None
        arrivals = self._extra_arrivals(state)
        if not self.cuts:
            full = self._movement_bound(state, self.full, arrivals)
            if not self.crossing_ferries:
                return handling + sum(full), handling, full, None
            islands = self._island_bound(state)
            return handling + sum(max(f, i) for f, i in zip(full, islands)), handling, full, None
        rest = self._movement_bound(state, self.rest, arrivals) if self.rest else [0] * self.num_components
        full = None
        if self._full_checks < FULL_CHECKS or self._full_wins * 20 > FULL_CHECKS:
            full = self._movement_bound(state, self.full, arrivals)
        return self._combine(state, handling, full, rest, count=True), handling, full, rest

    def _combine(self, state, handling, full, rest, count=False):
        """h_astar from its parts: handling + the sum over the components of
        max(full, cuts + max(rest, islands) + transfers)."""
        cuts, transfers = self._cuts_bound(state)
        islands = self._island_bound(state) if self.crossing_ferries else None
        movement = 0
        wins = False
        for c in range(self.num_components):
            split = cuts[c] + (max(rest[c], islands[c]) if islands else rest[c]) + transfers[c]
            if full is not None and full[c] > split:
                split = full[c]
                wins = True
            movement += split
        if count and full is not None:
            self._full_checks += 1
            self._full_wins += wins
        return handling + movement

    def _after_empty_sail(self, node, state):
        """If node's state came from its parent by sailing a ferry with no truck aboard, returns its h_astar entry
        (see _evaluate) built from the parent's entry, else None. Such a sail moves no truck and no package, so
        handling, _extra_arrivals and _movement_bound are all the same as the parent's (the metrics ignore where
        the ferries are, and only the trucks aboard a ferry depend on where it is docked). Where this ferry is docked
        matters only to _cuts_bound if it is a bridge (its side), and to _island_bound if it is a crossing ferry (the
        empty sails it counts); then those are computed again, otherwise the whole value is the same."""
        action = node.action
        if action is None or not action.startswith("SAIL"):
            return None
        j = self.ferry_index[int(action[5:action.index(",")])]
        if -j - 1 in state[0]:                  # trucks aboard sailed with it
            return None
        parent = self._h_cache.get(node.parent.state[:3])
        if parent is None:
            return None
        h, handling, full, rest = parent
        if handling == 0 or (j not in self.bridge_ferries and j not in self.crossing_ferries):
            return parent
        if not self.cuts:                       # then h = handling + max(full, islands), see _evaluate
            islands = self._island_bound(state)
            return handling + sum(max(f, i) for f, i in zip(full, islands)), handling, full, None
        return self._combine(state, handling, full, rest), handling, full, rest

    # ------------------------------------------------------------------------------------------------
    # Heuristic helpers
    # ------------------------------------------------------------------------------------------------

    def _extra_arrivals(self, state):
        """Returns (extra, empty), two dicts location -> count.

        extra[l]: how many times, at least, some truck must still arrive at location l, beyond the arrivals that
        cost nothing extra here (a truck standing at l, the first visit to l, which the spanning tree in
        _movement_bound already pays for, and a truck aboard a ferry that serves l, which may just DISEMBARK there).
        empty[l]: how many of the arrivals at l, at least, deliver nothing there (beyond the trucks standing at l and
        aboard a ferry that serves l).

        The packages lying at l must leave it inside trucks, and each departure carries at most max_truck (and two
        packages heavier than max_truck / 2 never fit together): that gives a least number of departures (see
        _trips), and every departure but those of the trucks standing at l now needs an arrival first. The packages
        that must reach l (and are not inside a truck standing there) must arrive inside trucks: that gives a least
        number of arrivals the same way. An arrival that delivers something at l brings at least one of those
        packages, so at most that many arrivals deliver."""
        trucks, packages = state[0], state[2]
        goals, weights = self.goals, self.weights
        standing = {}                           # location -> number of trucks standing there
        cheap = {}                              # location -> number of trucks aboard a ferry that serves it
        for pos in trucks:
            if pos >= 0:
                standing[pos] = standing.get(pos, 0) + 1
            else:
                for port in self.ferry_links[-pos - 1]:
                    cheap[port] = cheap.get(port, 0) + 1
        leaving = {}                            # location -> weights of the undelivered packages lying there
        coming = {}                             # location -> weights of the packages that must still arrive there
        for k, pos in enumerate(packages):
            goal = goals[k]
            if pos == goal or (pos < 0 and trucks[-pos - 1] == goal):
                continue
            if pos >= 0:
                leaving.setdefault(pos, []).append(weights[k])
            coming.setdefault(goal, []).append(weights[k])
        extra, empty = {}, {}
        trips = self._trips
        for l in leaving.keys() | coming.keys():
            here = standing.get(l, 0)
            near = cheap.get(l, 0)
            out = leaving.get(l)
            arriving = coming.get(l)
            departures = (trips(out) if out else 0) - here - near
            need = max(departures, (trips(arriving) if arriving else 0) - near) - (0 if here else 1)
            if need > 0:
                extra[l] = need
            unused = departures - (len(arriving) if arriving else 0)
            if unused > 0:
                empty[l] = unused
        return extra, empty

    def _trips(self, weights):
        """A least number of truck loads for these packages: no load is over max_truck, and two packages heavier
        than max_truck / 2 never share one."""
        if len(weights) == 1:
            return -(-weights[0] // self.max_truck)
        return max(-(-sum(weights) // self.max_truck), sum(1 for w in weights if 2 * w > self.max_truck))

    def _movement_bound(self, state, metric, arrivals):
        """For each component, the largest of three lower bounds on the movement cost that the metric counts:

        one_package: for a single package, the movement while it is inside some truck costs at least
              travel[from][to] (its route), and if it is lying on the ground, the first truck that loads it
              must first get to it. These two parts happen at different times, so they never share an action.
              We take the package for which this is largest.
        weight: every movement action carries at most a certain weight (see Metric.flow), so
              cost(action) >= cost(action) * (weight it carries) / (most it can carry). Summing over all the
              actions, and grouping by package, the movement cost is at least the sum over the packages of
              weight * flow[from][to].
        visits: every location that some truck must stand at in the future (where a package lies, or the
              destination of a package) must be reached by some truck. List, for each truck, the locations it
              is the first to reach, in the order it reaches them. Linking them into a path that starts at a
              "root" gives a tree that spans the root and all those locations, and each link costs no more than
              the piece of the truck's route it stands for (the root -> v link costs the cheapest start of any
              truck to v). So the weight of a minimum spanning tree is a lower bound. The pieces never share a
              drive, board or disembark, and a sail is shared fairly through Metric.shared.
              On top of that, each of the extra[l] further arrivals at l (see _extra_arrivals) costs at least
              detour[l]: cut the routes also at those arrivals; a piece x -> l -> y costs at least
              shared[x][l] + shared[l][y] >= shared[x][y] + detour[l], so the tree links still get their cost, and
              each further arrival adds detour[l] (a piece that ends at l, or leaves l and comes back, costs at
              least min over u of shared[u][l] >= detour[l]).
              The weight bound also gets metric.empty_detour[l] for each of the empty[l] arrivals at l that deliver
              nothing there: such an arrival either carries nothing on its last step into l (a cost the weight bound
              did not count), or carries packages that only pass through l (their routes got longer).
        arrivals is (extra, empty) from _extra_arrivals. Returns a list, one value per component.
        """
        trucks, ferries, packages = state[0], state[1], state[2]
        goals = self.goals
        travel, flow = metric.travel, metric.flow
        component = self.component
        num = self.num_components

        # rows[i][v] / rows_shared[i][v]: lower bounds on the cost for truck i to stand at location v
        rows, rows_shared = [], []
        for pos in trucks:
            if pos >= 0:
                rows.append(travel[pos])
                rows_shared.append(metric.shared[pos])
            else:
                j = -pos - 1
                rows.append(metric.aboard_travel[j][ferries[j]])
                rows_shared.append(metric.aboard_shared[j][ferries[j]])

        one_package = [0] * num
        weight_flow = [0] * num                 # in units of 1 / self.flow_unit
        required = [set() for _ in range(num)]  # locations that some truck must stand at in the future
        for k, pos in enumerate(packages):
            goal = goals[k]
            if pos == goal:
                continue
            c = component[goal]
            required[c].add(goal)
            if pos >= 0:                        # lying at pos: a truck must come, load, carry and unload it
                required[c].add(pos)
                pickup = INF
                for i in self.can_carry[k]:
                    if rows[i][pos] < pickup:
                        pickup = rows[i][pos]
                bound = pickup + travel[pos][goal]
                weight_flow[c] += self.weights[k] * flow[pos][goal]
            else:                               # inside truck i: it must be carried on and unloaded
                i = -pos - 1
                bound = rows[i][goal]
                loc = trucks[i]
                if loc >= 0:
                    weight_flow[c] += self.weights[k] * flow[loc][goal]
                else:
                    j = -loc - 1
                    weight_flow[c] += self.weights[k] * metric.aboard_flow[j][ferries[j]][goal]
            if bound > one_package[c]:
                one_package[c] = bound

        extra, empty = arrivals
        further = [0] * num                     # the cost of the further arrivals, by component
        for l, times in extra.items():
            further[component[l]] += times * metric.detour[l]
        for l, times in empty.items():
            weight_flow[component[l]] += times * metric.empty_detour[l]

        result = []
        for c in range(num):
            if not required[c]:
                result.append(0)
            elif weight_flow[c] == INF:
                result.append(INF)
            else:
                weight = -(-weight_flow[c] // self.flow_unit)   # rounded up: the true cost is an integer
                visits = self._spanning_tree_weight(required[c], rows_shared, metric.shared) + further[c]
                result.append(max(one_package[c], weight, visits))
        return result

    @staticmethod
    def _spanning_tree_weight(required, rows_shared, shared):
        """Prim's algorithm on the nodes {root} + required. The edge root-v costs the cheapest start of any truck
        to v, and the edge u-v costs shared[u][v]."""
        # best[i] = cheapest edge from the tree built so far to nodes[i]; the tree starts with the root only
        nodes = list(required)
        best = [min([row[v] for row in rows_shared]) for v in nodes]
        total = 0
        while nodes:
            i = best.index(min(best))
            total += best[i]
            row = shared[nodes[i]]
            nodes[i], best[i] = nodes[-1], best[-1]
            nodes.pop()
            best.pop()
            for i, v in enumerate(nodes):
                if row[v] < best[i]:
                    best[i] = row[v]
        return total

    def _cuts_bound(self, state):
        """For each component, a lower bound on the cost of the actions on its bridges (see _find_cuts).

        For a bridge with sides A and B, a "crossing" is a truck that stood on one side and then stands on the
        other. Let w_out / w_in be the weight that must get from A to B / from B to A, and caps_a / caps_b the
        (effective) capacities of the trucks on each side now. Lower bounds on the crossings:
          * A crossing carries at most max_truck, so A->B >= ceil(w_out / max_truck); and if side B needs a truck
            (a package lies there, or must get there) but has none, A->B >= 1. The same for B->A.
          * Every truck's crossings alternate between the two directions. The first crossing of each truck of B
            into A carries at most its capacity; any other crossing into A (by a truck of A, or a second one by a
            truck of B) comes after a crossing of the same truck out of A. So A->B >= ceil((w_in - sum(caps_b)) /
            max_truck), and the same the other way.
          * Total: say the trucks of A that cross out are the j biggest ones (the best case). Their first
            crossings carry at most top_j (their capacities together); every other crossing out of A carries at
            most max_truck and comes with its own earlier crossing in. So total >= j + 2 * ceil((w_out - top_j) /
            max_truck) for the best j (see _one_way). The same the other way.
        A road bridge costs one DRIVE per crossing. A ferry bridge costs a DISEMBARK per crossing, a BOARD per
        crossing (except for trucks already aboard), and 3 per SAIL: the sails from A to B must carry the
        crossings from A to B, at most kmax trucks each, and the ferry's sails alternate between the sides,
        starting from the side it is on now.

        Transfers. Let H be the trucks of A that hold packages that must get to B. A truck of H that never crosses
        to B must hand those packages over to another truck: an UNLOAD and a LOAD more for each of them (2), which
        the handling part of h_astar does not count. If X trucks of H cross, the crossings out of A are at least
        X, so the bridge costs at least cost(max(A->B, X)), and the packages of the other trucks of H (at least the
        |H| - X smallest numbers of them) cost 2 each more: the least of this over X, minus the bridge cost already
        counted, is a lower bound on (more for this bridge) + 2 * (transfers). The same the other way. One transfer
        may serve several bridges, so only the largest of these over the bridges of a component is used.

        Returns (totals, extras), each a list with one value per component.
        """
        trucks, ferries, packages = state[0], state[1], state[2]
        goals, weights = self.goals, self.weights
        # where each truck is: the location it stands at, or the port where its ferry is docked
        places = [pos if pos >= 0 else ferries[-pos - 1] for pos in trucks]
        # the undelivered packages: (where it is now, destination, weight, the truck it is inside or -1)
        todo = []
        for k, pos in enumerate(packages):
            if pos != goals[k]:
                if pos >= 0:
                    todo.append((pos, goals[k], weights[k], -1))
                else:
                    todo.append((places[-pos - 1], goals[k], weights[k], -pos - 1))
        aboard = [0] * len(ferries)
        for pos in trucks:
            if pos < 0:
                aboard[-pos - 1] += 1

        capacity = self.effective_capacity
        biggest = self.max_truck
        totals = [0] * self.num_components
        extras = [0] * self.num_components
        for side, j, _, component in self.cuts:
            w0 = w1 = 0                         # weight that must leave side 0 / side 1
            need0 = need1 = False               # some truck must stand somewhere on side 0 / side 1
            for loc, goal, w, inside in todo:
                lying = inside < 0
                s, g = side[loc], side[goal]
                if g == 0:
                    need0 = True
                elif g == 1:
                    need1 = True
                if lying:
                    if s == 0:
                        need0 = True
                    elif s == 1:
                        need1 = True
                if s != g and s >= 0 and g >= 0:
                    if s == 0:
                        w0 += w
                    else:
                        w1 += w
            if not (need0 or need1):
                continue                        # nothing to do on either side: no crossing is needed
            n0 = n1 = sum0 = sum1 = max0 = max1 = 0     # trucks on each side: how many, total and largest capacity
            for i, place in enumerate(places):
                s = side[place]
                if s == 0:
                    c = capacity[i]
                    n0 += 1
                    sum0 += c
                    if c > max0:
                        max0 = c
                elif s == 1:
                    c = capacity[i]
                    n1 += 1
                    sum1 += c
                    if c > max1:
                        max1 = c
            # The three bounds above. _one_way(w, caps) can only matter when w is more than the biggest truck on
            # that side: otherwise it is at most 1, and the crossings are already at least 1.
            out = -(-w0 // biggest)
            if w1 > sum1 and -(-(w1 - sum1) // biggest) > out:
                out = -(-(w1 - sum1) // biggest)
            if out == 0 and need1 and n1 == 0:
                out = 1
            back = -(-w1 // biggest)
            if w0 > sum0 and -(-(w0 - sum0) // biggest) > back:
                back = -(-(w0 - sum0) // biggest)
            if back == 0 and need0 and n0 == 0:
                back = 1
            least = 0                           # the bound on the total crossings from _one_way
            if w0 > max0:
                least = self._one_way(w0, [capacity[i] for i, place in enumerate(places) if side[place] == 0])
            if w1 > max1:
                least = max(least, self._one_way(w1, [capacity[i] for i, place in enumerate(places)
                                                      if side[place] == 1]))
            dock = side[ferries[j]] if j >= 0 else 0
            base = self._cut_cost(j, out, back, least, dock, aboard)
            totals[component] += base

            # transfers, in each direction (see above)
            for s, crossing, trucks_here in ((0, out, n0), (1, back, n1)):
                if (w0 if s == 0 else w1) == 0 or trucks_here <= crossing:
                    continue
                holders = {}                    # truck of side s -> how many of its packages must leave side s
                for loc, goal, w, inside in todo:
                    if inside >= 0 and side[loc] == s and side[goal] == 1 - s:
                        holders[inside] = holders.get(inside, 0) + 1
                if len(holders) <= crossing:
                    continue
                counts = sorted(holders.values())
                best = INF
                for x in range(len(counts) + 1):
                    if s == 0:
                        cost = self._cut_cost(j, max(out, x), back, least, dock, aboard)
                    else:
                        cost = self._cut_cost(j, out, max(back, x), least, dock, aboard)
                    best = min(best, cost + 2 * sum(counts[:len(counts) - x]))
                extras[component] = max(extras[component], best - base)
        return totals, extras

    def _cut_cost(self, j, out, back, least, dock, aboard):
        """The cost of a bridge with at least out crossings from side 0, back crossings from side 1, and least
        crossings in total (see _cuts_bound). j: the ferry, or -1 for a road; dock: the side ferry j is on."""
        crossings = max(out + back, least)
        if j < 0:                               # a road: one DRIVE per crossing
            return crossings
        k = self.ferry_capacity[j]
        a, b = -(-out // k), -(-back // k)      # sails needed from side 0 and from side 1
        if dock == 0:
            sails = 2 * a - 1 if a > b else 2 * b
        else:
            sails = 2 * b - 1 if b > a else 2 * a
        return crossings + max(0, crossings - aboard[j]) + SAIL_COST * sails

    def _island_bound(self, state):
        """For each component, a lower bound on the cost of the actions of the crossing ferries (see __init__).

        A truck gets from one island to another only on a crossing ferry: it BOARDs it at a port of one island, the
        ferry SAILs, and the truck DISEMBARKs at a port of another island. So an undelivered package that is not on
        the island of its destination must still be inside a truck that DISEMBARKs from a crossing ferry onto that
        island; that truck BOARDed on another island, so before that the ferry SAILs with it aboard; and the
        package must also be inside a truck that BOARDs a crossing ferry on its own island (to leave it), unless it
        is inside a truck aboard a crossing ferry now. A package inside a truck aboard a crossing ferry that is docked
        at its destination's island still needs the DISEMBARK, but maybe nothing else.
        Each of these actions moves one truck, which carries at most max_truck. So, for each island, there are at
        least ceil(weight / max_truck) DISEMBARKs onto it, BOARDs on it, and crossings onto it, where the weight is
        that of the packages that need such an action there. Each crossing has its own truck on a SAIL to that
        island, and one SAIL carries at most kmax trucks (the largest capacity of a crossing ferry in the component)
        and ends at one island: so at least ceil(crossings / kmax) SAILs to each island.
        Empty sails: if some package must BOARD a crossing ferry on an island where no crossing ferry is docked now,
        a crossing ferry must first SAIL to that island. If no crossing onto that island is counted, this SAIL is
        one more (it ends at an island that no other counted SAIL ends at).
        """
        trucks, ferries, packages = state[0], state[1], state[2]
        island, goals, weights = self.island, self.goals, self.weights
        onto, leave, cross = {}, {}, {}         # island -> weight that needs a DISEMBARK onto / BOARD on / crossing
        for k, pos in enumerate(packages):
            goal = goals[k]
            if pos == goal:
                continue
            target = island[goal]
            w = weights[k]
            sailing = False                     # inside a truck aboard a crossing ferry
            if pos >= 0:
                here = island[pos]
            else:
                loc = trucks[-pos - 1]
                if loc >= 0:
                    here = island[loc]
                else:
                    j = -loc - 1
                    here = island[ferries[j]]
                    sailing = j in self.crossing_ferries
            if sailing:
                onto[target] = onto.get(target, 0) + w
                if here != target:
                    cross[target] = cross.get(target, 0) + w
            elif here != target:
                leave[here] = leave.get(here, 0) + w
                onto[target] = onto.get(target, 0) + w
                cross[target] = cross.get(target, 0) + w
        biggest = self.max_truck
        result = [0] * self.num_components
        for table in (onto, leave):
            for i, w in table.items():
                result[self.island_component[i]] += -(-w // biggest)
        for i, w in cross.items():
            c = self.island_component[i]
            if self.crossing_kmax[c]:               # (no crossing ferry there: the package can never get there)
                result[c] += SAIL_COST * -(-(-(-w // biggest)) // self.crossing_kmax[c])
        docked = {island[ferries[j]] for j in self.crossing_ferries}
        for i in leave:
            if i not in cross and i not in docked:  # a crossing ferry must sail to this island first
                result[self.island_component[i]] += SAIL_COST
        return result

    def _one_way(self, w, caps):
        """min over j of: j + 2 * ceil((w - (the j biggest capacities together)) / max_truck)."""
        if w <= 0:
            return 0
        best = 2 * -(-w // self.max_truck)
        carried = 0
        for j, cap in enumerate(sorted(caps, reverse=True), 1):
            carried += cap
            left = w - carried
            best = min(best, j + (2 * -(-left // self.max_truck) if left > 0 else 0))
            if left <= 0:
                break
        return best


def create_logistics_problem(game):
    print("<<create_logistics_problem")
    """ Create a logistics problem, based on the description.
    game - dictionary as described in pdf file"""
    return LogisticsProblem(game)


if __name__ == '__main__':
    ex1_check.main()
