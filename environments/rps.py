import random

from .base import Environment, draw_text

NAMES = ["Pierre", "Feuille", "Ciseaux"]


class TwoRoundRPS(Environment):
    """Deux rounds de Pierre-Feuille-Ciseaux.
    L'adversaire joue au hasard au round 1, puis rejoue FORCEMENT
    le choix de l'agent du round 1 au round 2.
    Actions : 0 = Pierre, 1 = Feuille, 2 = Ciseaux.
    Récompense par round : +1 gagné, -1 perdu, 0 égalité.
    États : 0 = round 1 ; 1 + premier_choix = round 2 ; 4 = terminé.
    """

    NAME = "Two Round Rock Paper Scissors"

    def __init__(self):
        self.reset()

    def num_states(self) -> int:
        return 5

    def num_actions(self) -> int:
        return 3

    def reset(self) -> None:
        self.round = 0
        self.first_choice = None
        self.history = []  # (choix_agent, choix_adversaire, reward)
        self._score = 0.0

    def state_id(self) -> int:
        if self.round == 0:
            return 0
        if self.round == 1:
            return 1 + self.first_choice
        return 4

    def available_actions(self) -> list[int]:
        return [] if self.is_game_over() else [0, 1, 2]

    def is_game_over(self) -> bool:
        return self.round >= 2

    def score(self) -> float:
        return self._score

    @staticmethod
    def _result(a: int, b: int) -> float:
        if a == b:
            return 0.0
        return 1.0 if (a - b) % 3 == 1 else -1.0

    def step(self, action: int) -> float:
        if self.round == 0:
            opponent = random.randint(0, 2)
            self.first_choice = action
        else:
            opponent = self.first_choice
        reward = self._result(action, opponent)
        self.history.append((action, opponent, reward))
        self.round += 1
        self._score += reward
        return reward

    def action_name(self, action: int) -> str:
        return NAMES[action]

    def get_transitions(self, state: int, action: int) -> list[tuple[int, float, float]]:
        if state == 0:
            transitions = []
            for opponent in range(3):
                reward = self._result(action, opponent)
                next_state = 1 + action
                transitions.append((next_state, 1 / 3, reward))
            return transitions
        else:
            first_choice = state - 1
            reward = self._result(action, first_choice)
            return [(4, 1.0, reward)]

    def render(self, screen, font) -> None:
        x = 120
        draw_text(screen, font, f"Round : {min(self.round + 1, 2)} / 2", x, 160)
        for i, (agent, opp, reward) in enumerate(self.history):
            line = (f"Round {i + 1} :  Vous = {NAMES[agent]:8s}  "
                    f"Adversaire = {NAMES[opp]:8s}  ->  reward {reward:+.0f}")
            draw_text(screen, font, line, x, 220 + i * 40)
        if self.round == 1:
            draw_text(screen, font,
                      f"L'adversaire va jouer votre 1er choix : {NAMES[self.first_choice]}",
                      x, 330, (240, 210, 60))
