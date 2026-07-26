import random
from typing import List, Tuple

from env.model_free_env import ModelFreeEnv


class MontyHallEnv(ModelFreeEnv):

    def __init__(self, nb_door: int):
        self.nb_door = nb_door
        self.reset()

    def reset(self):
        self.winning_door = random.randrange(self.nb_door)
        self.remaining_doors = list(range(self.nb_door))
        self.deleted_doors = []
        self.chosen_door = None
        self.nb_action_done = 0
        self.done = False
        self._score = 0.0

    def step(self, action: int):
        if self.is_game_over():
            raise Exception("Game is already over")

        if action not in self.available_actions():
            raise Exception("Invalid action")

        self.chosen_door = action
        self.nb_action_done += 1

        if self.nb_action_done < self.nb_door - 1:
            losers = [d for d in self.remaining_doors
                      if d != self.chosen_door and d != self.winning_door]
            deleted = random.choice(losers)
            self.remaining_doors.remove(deleted)
            self.deleted_doors.append(deleted)
            return

        self.done = True
        self._score += 1.0 if self.chosen_door == self.winning_door else 0.0

    def is_game_over(self) -> bool:
        return self.done

    def current_state(self) -> int:
        # le masque des portes restantes + la porte choisie : sans ca l'agent
        # n'a aucun moyen de distinguer "garder" de "changer"
        if self.done:
            return self.maximum_states_count() - 1
        if self.chosen_door is None:
            return 0
        mask = sum(1 << d for d in self.remaining_doors)
        return 1 + mask * self.nb_door + self.chosen_door

    def available_actions(self) -> List[int]:
        return [] if self.done else list(self.remaining_doors)

    def score(self) -> float:
        return self._score

    def maximum_states_count(self) -> int:
        return 1 + (1 << self.nb_door) * self.nb_door + 1

    def maximum_actions_count(self) -> int:
        return self.nb_door

    def _model_state_id(self, remaining_doors, chosen_door: int) -> int:
        mask = sum(1 << d for d in remaining_doors)
        return 1 + mask * self.nb_door + chosen_door

    def _check_model_supported(self):
        if self.nb_door != 3:
            raise NotImplementedError(
                f"modele exact indisponible a {self.nb_door} portes : l'etat "
                "(masque, porte_choisie) n'est pas markovien des que l'agent peut "
                "changer plusieurs fois de porte"
            )

    def num_states(self) -> int:
        return self.maximum_states_count()

    def is_terminal_state(self, state: int) -> bool:
        self._check_model_supported()

        if state == self.maximum_states_count() - 1:
            return True
        if state == 0:
            return False

        mask, chosen_door = divmod(state - 1, self.nb_door)
        return not (bin(mask).count("1") == 2 and mask & (1 << chosen_door))

    def get_available_actions_for_state(self, state: int) -> List[int]:
        self._check_model_supported()

        if self.is_terminal_state(state):
            return []
        if state == 0:
            return list(range(self.nb_door))

        mask, _ = divmod(state - 1, self.nb_door)
        return [d for d in range(self.nb_door) if mask & (1 << d)]

    def get_transitions(self, state: int, action: int) -> List[Tuple[int, float, float]]:
        self._check_model_supported()

        if state == 0:
            # une porte perdante non choisie est retiree : il reste la porte
            # choisie et une autre, chacune avec la probabilite 1/2
            return [(self._model_state_id({action, autre}, action), 0.5, 0.0)
                    for autre in range(self.nb_door) if autre != action]

        mask, premiere_porte = divmod(state - 1, self.nb_door)
        # garder la porte d'origine gagne 1/3 du temps, changer gagne 2/3
        p_gagne = 1 / 3 if action == premiere_porte else 2 / 3
        terminal = self.maximum_states_count() - 1
        return [(terminal, p_gagne, 1.0), (terminal, 1 - p_gagne, 0.0)]
