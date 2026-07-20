import random
from typing import List
from env.model_free_env import ModelFreeEnv


class MontyHallEnv(ModelFreeEnv):
    def __init__(self, nb_door: int):
        self.static_nb_door = nb_door
        self.nb_door = nb_door
        self.is_choice_door = None
        self.is_deleted_door = []
        self.is_win_door = random.choice(range(self.static_nb_door))

    def reset(self):
        self.is_choice_door = None
        self.is_deleted_door = []
        self.nb_door = self.static_nb_door
        self.is_win_door = random.choice(range(self.static_nb_door))

    def step(self, action: int):
        if action not in self.available_actions():
            raise Exception("Invalid action")

        if self.is_game_over():
            raise Exception("Game is already over")

        self.is_choice_door = action

        self.is_deleted_door.append(random.choice([
            x for x in range(self.static_nb_door)
            if x != self.is_choice_door and x != self.is_win_door
        ]))

        self.nb_door -= 1

    def is_game_over(self) -> bool:
        return self.nb_door <= 1

    def current_state(self) -> int:
        return self.static_nb_door - self.nb_door

    def available_actions(self) -> List[int]:
        return [
            x for x in range(self.static_nb_door)
            if x not in self.is_deleted_door and x != self.is_choice_door
        ]

    def score(self) -> float:
        if self.is_choice_door is None:
            return 0

        if not self.is_game_over():
            return 0

        return 1 if self.is_choice_door == self.is_win_door else -1

    def maximum_states_count(self) -> int:
        return self.static_nb_door

    def maximum_actions_count(self) -> int:
        return self.static_nb_door
