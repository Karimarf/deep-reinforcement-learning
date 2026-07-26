import random
from typing import List

from env.model_free_env import ModelFreeEnv


class MontyHallEnv(ModelFreeEnv):
    """Monty Hall a N portes.

    Action = numero de porte, choisie parmi les portes encore en jeu. La porte
    deja choisie reste disponible : l'agent peut donc garder OU changer.
    Apres chaque action une porte perdante non choisie est retiree, sauf la
    derniere action qui ouvre la porte et termine la partie.
    Etats : 0 = debut ; 1 + masque_portes_restantes * N + porte_choisie ;
    dernier etat = termine.
    Recompense : 1.0 si la porte finale est gagnante, sinon 0.0.
    """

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
