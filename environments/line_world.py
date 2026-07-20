import pygame

from .base import Environment, draw_text


class LineWorld(Environment):
    """Ligne de cases. L'agent part du milieu.
    Case tout à gauche : terminal, récompense -1. Tout à droite : terminal, +1.
    Actions : 0 = gauche, 1 = droite.
    """

    NAME = "Line World"

    def __init__(self, size: int = 7):
        self.size = size
        self.reset()

    def num_states(self) -> int:
        return self.size

    def num_actions(self) -> int:
        return 2

    def reset(self) -> None:
        self.pos = self.size // 2
        self._score = 0.0

    def state_id(self) -> int:
        return self.pos

    def available_actions(self) -> list[int]:
        return [] if self.is_game_over() else [0, 1]

    def is_game_over(self) -> bool:
        return self.pos == 0 or self.pos == self.size - 1

    def score(self) -> float:
        return self._score

    def step(self, action: int) -> float:
        self.pos += -1 if action == 0 else 1
        reward = 0.0
        if self.pos == 0:
            reward = -1.0
        elif self.pos == self.size - 1:
            reward = 1.0
        self._score += reward
        return reward

    def get_transitions(self, state: int, action: int) -> list[tuple[int, float, float]]:
        next_state = state + (-1 if action == 0 else 1)
        reward = 0.0
        if next_state == 0:
            reward = -1.0
        elif next_state == self.size - 1:
            reward = 1.0
        return [(next_state, 1.0, reward)]

    def is_terminal_state(self, state: int) -> bool:
        return state == 0 or state == self.size - 1

    def get_available_actions_for_state(self, state: int) -> list[int]:
        return [] if self.is_terminal_state(state) else [0, 1]

    def action_name(self, action: int) -> str:
        return "Gauche" if action == 0 else "Droite"

    def render(self, screen, font) -> None:
        cell = 70
        x0 = (screen.get_width() - self.size * cell) // 2
        y0 = 220
        for i in range(self.size):
            rect = pygame.Rect(x0 + i * cell, y0, cell - 4, cell - 4)
            color = (60, 60, 75)
            if i == 0:
                color = (140, 60, 60)
            elif i == self.size - 1:
                color = (60, 140, 60)
            pygame.draw.rect(screen, color, rect)
        # agent
        cx = x0 + self.pos * cell + (cell - 4) // 2
        pygame.draw.circle(screen, (240, 210, 60), (cx, y0 + (cell - 4) // 2), 22)
        draw_text(screen, font, "-1", x0 + 15, y0 + cell + 10)
        draw_text(screen, font, "+1", x0 + (self.size - 1) * cell + 15, y0 + cell + 10)
