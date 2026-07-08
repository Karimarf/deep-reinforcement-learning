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
