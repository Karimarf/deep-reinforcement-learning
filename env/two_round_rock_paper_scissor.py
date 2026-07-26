import random
from typing import List

from env.model_free_env import ModelFreeEnv


class TwoRockPaperScissorEnv(ModelFreeEnv):
    """Deux manches de pierre-feuille-ciseaux.

    L'adversaire joue au hasard a la manche 1, puis rejoue FORCEMENT l'action
    que l'agent a jouee a la manche 1.
    Actions : 0 = pierre, 1 = feuille, 2 = ciseaux.
    Etats : 0 = manche 1 ; 1 + action_manche_1 = manche 2 ; 4 = termine.
    Recompense par manche : +1 gagne, -1 perdu, 0 egalite.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.nb_run = 0
        self.first_action = None
        self.agent_last_action = None
        self.adversary_last_action = None
        self._score = 0.0

    def step(self, action: int):
        if self.is_game_over():
            raise Exception("Game is already over")

        if action not in self.available_actions():
            raise Exception("Invalid action")

        # l'adversaire est tire une seule fois par manche, ici et pas dans score()
        if self.nb_run == 0:
            adversary_action = random.randint(0, 2)
            self.first_action = action
        else:
            adversary_action = self.first_action

        self._score += self.round_result(action, adversary_action)
        self.agent_last_action = action
        self.adversary_last_action = adversary_action
        self.nb_run += 1

    @staticmethod
    def round_result(agent_action: int, adversary_action: int) -> float:
        if agent_action == adversary_action:
            return 0.0
        return 1.0 if (agent_action - adversary_action) % 3 == 1 else -1.0

    def is_game_over(self) -> bool:
        return self.nb_run >= 2

    def current_state(self) -> int:
        # la manche 1 doit figurer dans l'etat : sans ca l'agent ne peut pas
        # apprendre a contrer l'adversaire qui va la rejouer
        if self.nb_run == 0:
            return 0
        if self.nb_run == 1:
            return 1 + self.first_action
        return 4

    def available_actions(self) -> List[int]:
        return [] if self.is_game_over() else [0, 1, 2]

    def score(self) -> float:
        return self._score

    def maximum_states_count(self) -> int:
        return 5

    def maximum_actions_count(self) -> int:
        return 3
