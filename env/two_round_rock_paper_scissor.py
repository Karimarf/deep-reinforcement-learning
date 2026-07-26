import random
from typing import List, Tuple

from env.model_free_env import ModelFreeEnv


class TwoRockPaperScissorEnv(ModelFreeEnv):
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

    def num_states(self) -> int:
        return self.maximum_states_count()

    def is_terminal_state(self, state: int) -> bool:
        return state == 4

    def get_available_actions_for_state(self, state: int) -> List[int]:
        return [] if self.is_terminal_state(state) else [0, 1, 2]

    def get_transitions(self, state: int, action: int) -> List[Tuple[int, float, float]]:
        if state == 0:
            # manche 1 : l'adversaire joue uniformement au hasard
            return [(1 + action, 1 / 3, self.round_result(action, adversaire))
                    for adversaire in range(3)]

        # manche 2 : l'adversaire rejoue l'action jouee par l'agent en manche 1
        premiere_action = state - 1
        return [(4, 1.0, self.round_result(action, premiere_action))]
