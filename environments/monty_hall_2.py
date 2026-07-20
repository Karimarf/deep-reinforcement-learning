import random

from .base import Environment
from .monty_hall_1 import _render_doors


class MontyHall2(Environment):

    NAME = "Monty Hall niveau 2"
    N_DOORS = 5

    def __init__(self):
        self.reset()

    def num_states(self) -> int:
        return 1 + (1 << self.N_DOORS) * self.N_DOORS + 1

    def num_actions(self) -> int:
        return self.N_DOORS

    def reset(self) -> None:
        self.winning = random.randrange(self.N_DOORS)
        self.remaining = list(range(self.N_DOORS))
        self.removed_doors = []
        self.chosen = None
        self.n_actions_done = 0
        self.done = False
        self._score = 0.0

    def state_id(self) -> int:
        if self.done:
            return self.num_states() - 1
        if self.chosen is None:
            return 0
        mask = sum(1 << d for d in self.remaining)
        return 1 + mask * self.N_DOORS + self.chosen

    def available_actions(self) -> list[int]:
        return [] if self.done else list(self.remaining)

    def is_game_over(self) -> bool:
        return self.done

    def score(self) -> float:
        return self._score

    def step(self, action: int) -> float:
        self.chosen = action
        self.n_actions_done += 1
        if self.n_actions_done < 4:
            losers = [d for d in self.remaining
                      if d != self.chosen and d != self.winning]
            removed = random.choice(losers)
            self.remaining.remove(removed)
            self.removed_doors.append(removed)
            return 0.0
        self.done = True
        reward = 1.0 if self.chosen == self.winning else 0.0
        self._score += reward
        return reward

    def action_name(self, action: int) -> str:
        return f"Porte {chr(65 + action)}"

    def render(self, screen, font) -> None:
        _render_doors(self, screen, font)

    def _decode(self, state: int):
        """Retourne (mask, chosen) à partir d'un state_id, ou None si état fantôme."""
        if state == 0 or self.is_terminal_state(state):
            return None
        mask = (state - 1) // self.N_DOORS
        chosen = (state - 1) % self.N_DOORS
        if not (mask & (1 << chosen)):
            return None  # état fantôme : chosen n'est pas dans mask
        return mask, chosen

    def get_transitions(self, state: int, action: int) -> list[tuple[int, float, float]]:
        if state == 0:
            mask = (1 << self.N_DOORS) - 1
            next_state = 1 + mask * self.N_DOORS + action
            return [(next_state, 1.0, 0.0)]

        decoded = self._decode(state)
        if decoded is None:
            return [(state, 1.0, 0.0)]  # état fantôme : transition neutre, jamais réellement utilisée

        mask, _ = decoded
        remaining = [d for d in range(self.N_DOORS) if mask & (1 << d)]
        chosen = action

        if len(remaining) == 2:
            p_win = 1 / len(remaining)
            return [
                (self.num_states() - 1, p_win, 1.0),
                (self.num_states() - 1, 1 - p_win, 0.0),
            ]

        candidates = [d for d in remaining if d != chosen]
        transitions = []
        p_each_candidate_removed_given_not_winning = 1 / (len(candidates) - 1)
        for removed in candidates:
            p_removed = (1 - 1 / len(remaining)) * p_each_candidate_removed_given_not_winning
            new_mask = mask & ~(1 << removed)
            next_state = 1 + new_mask * self.N_DOORS + chosen
            transitions.append((next_state, p_removed, 0.0))
        return transitions

    def is_terminal_state(self, state: int) -> bool:
        if state == self.num_states() - 1:
            return True
        if state == 0:
            return False
        mask = (state - 1) // self.N_DOORS
        chosen = (state - 1) % self.N_DOORS
        if not (mask & (1 << chosen)):
            return True  # état fantôme, traité comme terminal
        return False

    def get_available_actions_for_state(self, state: int) -> list[int]:
        if self.is_terminal_state(state):
            return []
        if state == 0:
            return list(range(self.N_DOORS))
        mask = (state - 1) // self.N_DOORS
        return [d for d in range(self.N_DOORS) if mask & (1 << d)]