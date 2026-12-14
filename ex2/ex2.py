
class Controller:
    """Stochastic Island Logistics controller. See the assignment PDF for the rules."""

    def __init__(self, game):
        """game: the read-only problem information and the getters of the run.
        Precompute what you need here."""
        self.game = game

    def choose_next_action(self, state):
        """Return one legal action string, for example "DRIVE{10,1,2}" or "RESET".

        state = (trucks_t, ferries_t, packages_t, total_packages_remaining)
        """
        raise NotImplementedError
