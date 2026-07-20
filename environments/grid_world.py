import pygame

from .base import Environment, draw_text


class GridWorld(Environment):
    """Grille 5x5. L'agent part en haut à gauche (0, 0).
    Case en bas à droite : terminal, récompense +1.
    Case en haut à droite : terminal, récompense -1.
    Actions : 0 = gauche, 1 = droite, 2 = haut, 3 = bas.
    Sortir de la grille laisse l'agent sur place.
    """

    NAME = "Grid World"

    def __init__(self, width: int = 5, height: int = 5):
        self.width = width
        self.height = height
        self.goal = (width - 1, height - 1)
        self.trap = (width - 1, 0)
        self.reset()

    def num_states(self) -> int:
        return self.width * self.height

    def num_actions(self) -> int:
        return 4

    def reset(self) -> None:
        self.pos = (0, 0)
        self._score = 0.0

    def state_id(self) -> int:
        x, y = self.pos
        return y * self.width + x

    def available_actions(self) -> list[int]:
        return [] if self.is_game_over() else [0, 1, 2, 3]

    def is_game_over(self) -> bool:
        return self.pos == self.goal or self.pos == self.trap

    def score(self) -> float:
        return self._score

    def get_transitions(self, state: int, action: int) -> list[tuple[int, float, float]]:
        x = state % self.width
        y = state // self.width
        dx, dy = [(-1, 0), (1, 0), (0, -1), (0, 1)][action]
        nx, ny = x + dx, y + dy
        if not (0 <= nx < self.width and 0 <= ny < self.height):
            nx, ny = x, y  # sortie de grille = reste sur place
        next_state = ny * self.width + nx
        reward = 0.0
        if (nx, ny) == self.goal:
            reward = 1.0
        elif (nx, ny) == self.trap:
            reward = -1.0
        return [(next_state, 1.0, reward)]

    def is_terminal_state(self, state: int) -> bool:
        x = state % self.width
        y = state // self.width
        return (x, y) == self.goal or (x, y) == self.trap

    def get_available_actions_for_state(self, state: int) -> list[int]:
        return [] if self.is_terminal_state(state) else [0, 1, 2, 3]

    def step(self, action: int) -> float:
        x, y = self.pos
        dx, dy = [(-1, 0), (1, 0), (0, -1), (0, 1)][action]
        nx, ny = x + dx, y + dy
        if 0 <= nx < self.width and 0 <= ny < self.height:
            self.pos = (nx, ny)
        reward = 0.0
        if self.pos == self.goal:
            reward = 1.0
        elif self.pos == self.trap:
            reward = -1.0
        self._score += reward
        return reward

    def action_name(self, action: int) -> str:
        return ["Gauche", "Droite", "Haut", "Bas"][action]

    def render(self, screen, font) -> None:
        cell = 70
        x0 = (screen.get_width() - self.width * cell) // 2
        y0 = 120
        for gy in range(self.height):
            for gx in range(self.width):
                rect = pygame.Rect(x0 + gx * cell, y0 + gy * cell, cell - 4, cell - 4)
                color = (60, 60, 75)
                if (gx, gy) == self.goal:
                    color = (60, 140, 60)
                elif (gx, gy) == self.trap:
                    color = (140, 60, 60)
                pygame.draw.rect(screen, color, rect)
        gx, gy = self.goal
        draw_text(screen, font, "+1", x0 + gx * cell + 18, y0 + gy * cell + 20)
        tx, ty = self.trap
        draw_text(screen, font, "-1", x0 + tx * cell + 18, y0 + ty * cell + 20)
        ax, ay = self.pos
        cx = x0 + ax * cell + (cell - 4) // 2
        cy = y0 + ay * cell + (cell - 4) // 2
        pygame.draw.circle(screen, (240, 210, 60), (cx, cy), 22)
