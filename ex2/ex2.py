"""Assignment 2: a controller for the stochastic Island Logistics domain (work in progress)."""
import random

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


class Controller:
    """Stochastic Island Logistics controller. See the assignment PDF for the rules."""

    def __init__(self, game):
        self.game = game
        self.model = Model(game)
        self.fallbacks = 0              # times the safety net replaced the policy; the tests require 0
        self.fallback_reason = None
        self._random = random.Random(0)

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
        """Placeholder of stage 1: a random legal action. The real policy comes in stage 2."""
        return self._random.choice(self.model.legal_actions(state))
