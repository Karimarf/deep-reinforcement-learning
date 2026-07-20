import random

import pygame

from .base import Environment, draw_text


class MontyHall1(Environment):
    """Monty Hall à 3 portes (A, B, C).
    Étape 1 : choisir une porte (actions 0, 1, 2).
    Une porte perdante non choisie est alors retirée.
    Étape 2 : action 0 = garder sa porte, action 1 = changer.
    Récompense finale : 1.0 si la porte ouverte est gagnante, sinon 0.0.
    États : 0 = début ; 1 + porte_choisie = étape 2 ; 4 = terminé.
    """

    NAME = "Monty Hall niveau 1"
    N_DOORS = 3

    def __init__(self):
        self.reset()

    def num_states(self) -> int:
        return 5

    def num_actions(self) -> int:
        return 3

    def reset(self) -> None:
        self.winning = random.randrange(self.N_DOORS)
        self.chosen = None
        self.removed = None
        self.done = False
        self._score = 0.0

    def state_id(self) -> int:
        if self.done:
            return 4
        if self.chosen is None:
            return 0
        return 1 + self.chosen

    def available_actions(self) -> list[int]:
        if self.done:
            return []
        if self.chosen is None:
            return [0, 1, 2]  # choisir une porte
        return [0, 1]  # garder / changer

    def is_game_over(self) -> bool:
        return self.done

    def score(self) -> float:
        return self._score

    def step(self, action: int) -> float:
        if self.chosen is None:
            self.chosen = action
            losers = [d for d in range(self.N_DOORS)
                      if d != self.chosen and d != self.winning]
            self.removed = random.choice(losers)
            return 0.0
        if action == 1:  # changer pour la porte restante
            self.chosen = next(d for d in range(self.N_DOORS)
                               if d != self.chosen and d != self.removed)
        self.done = True
        reward = 1.0 if self.chosen == self.winning else 0.0
        self._score += reward
        return reward

    def action_name(self, action: int) -> str:
        if self.chosen is None:
            return f"Porte {chr(65 + action)}"
        return "Garder" if action == 0 else "Changer"

    def render(self, screen, font) -> None:
        _render_doors(self, screen, font)

    def get_transitions(self, state: int, action: int) -> list[tuple[int, float, float]]:
        if state == 0:
            next_state = 1 + action
            return [(next_state, 1.0, 0.0)]
        else:
            chosen = state - 1
            if action == 0:
                return [
                    (4, 1 / 3, 1.0),
                    (4, 2 / 3, 0.0),
                ]
            else:
                return [
                    (4, 1 / 3, 0.0),
                    (4, 2 / 3, 1.0),
                ]


    def is_terminal_state(self, state: int) -> bool:
        return state == 4

    def get_available_actions_for_state(self, state: int) -> list[int]:
        if state == 4:
            return []
        if state == 0:
            return [0, 1, 2]
        return [0, 1]


def _render_doors(env, screen, font):
    """Affichage commun aux deux niveaux de Monty Hall."""
    w, gap = 100, 30
    n = env.N_DOORS
    x0 = (screen.get_width() - n * w - (n - 1) * gap) // 2
    y0 = 180
    removed = getattr(env, "removed_doors", None)
    if removed is None:
        removed = [env.removed] if env.removed is not None else []
    for d in range(n):
        rect = pygame.Rect(x0 + d * (w + gap), y0, w, 160)
        color = (120, 85, 50)
        if d in removed:
            color = (45, 45, 50)
        if env.done:
            if d == env.winning:
                color = (60, 140, 60)
            elif d == env.chosen:
                color = (140, 60, 60)
        pygame.draw.rect(screen, color, rect)
        if d == env.chosen and not env.done:
            pygame.draw.rect(screen, (240, 210, 60), rect, 4)
        draw_text(screen, font, chr(65 + d), rect.x + w // 2 - 8, rect.y + 65)
        if d in removed:
            draw_text(screen, font, "X", rect.x + w // 2 - 8, rect.y + 100, (200, 80, 80))
    if env.done:
        msg = "GAGNE ! (+1)" if env.chosen == env.winning else "Perdu... (0)"
        draw_text(screen, font, msg, x0, y0 + 190, (240, 210, 60))
    elif env.chosen is None:
        draw_text(screen, font, "Choisissez une porte", x0, y0 + 190)
