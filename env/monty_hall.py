import random
from typing import Dict, List, Tuple

from env.model_free_env import ModelFreeEnv


class MontyHallEnv(ModelFreeEnv):
    """Monty Hall a N portes.

    L'etat est l'HISTORIQUE OBSERVABLE de la partie : la suite des couples
    (porte choisie, porte retiree par le presentateur). L'encodage precedent,
    (masque des portes restantes, porte choisie), etait plus compact mais perdait
    une information necessaire.

    Mesure sur 400 000 parties a 5 portes, avec l'ancien encodage : pour un MEME
    etat, la probabilite que la porte tenue soit la gagnante valait 0,344 pour un
    agent ayant deja change de porte contre 0,196 pour un agent n'ayant jamais
    change. Deux dynamiques differentes sous une meme description : la propriete
    de Markov etait violee, et la programmation dynamique renvoyait donc des
    valeurs fausses.

    Avec l'historique complet, la croyance sur la porte gagnante se deduit
    entierement de l'etat, et le modele redevient exact. Le cout est le nombre
    d'etats : 1 702 a 5 portes contre 162 auparavant, ce qui reste modeste.
    """

    def __init__(self, nb_door: int):
        self.nb_door = nb_door
        self._historiques = self._enumerer_historiques()
        self._identifiant = {h: i for i, h in enumerate(self._historiques)}
        self._terminal = len(self._historiques)
        self.reset()

    # ------------------------------------------------------------ enumeration

    def _enumerer_historiques(self) -> List[Tuple]:
        """Tous les historiques atteignables, l'indice dans la liste fait l'etat.

        Un historique est une suite de couples (choisie, retiree). Le presentateur
        retire nb_door - 2 portes, l'agent choisit donc nb_door - 1 fois : les
        historiques comptent de 0 a nb_door - 2 couples.
        """
        historiques = [()]
        courant = [((), set(range(self.nb_door)))]

        for _ in range(self.nb_door - 2):
            suivant = []
            for historique, restantes in courant:
                for choisie in sorted(restantes):
                    for retiree in sorted(restantes - {choisie}):
                        nouvel = historique + ((choisie, retiree),)
                        suivant.append((nouvel, restantes - {retiree}))
                        historiques.append(nouvel)
            courant = suivant

        return historiques

    def _restantes(self, historique) -> List[int]:
        retirees = {retiree for (_, retiree) in historique}
        return [d for d in range(self.nb_door) if d not in retirees]

    def _croyance(self, historique) -> Dict[int, float]:
        """P(porte gagnante = d) sachant l'historique observe.

        Mise a jour bayesienne a chaque retrait : le presentateur ne retire
        jamais la porte tenue ni la gagnante, et tire uniformement parmi les
        autres. Voir une porte retiree est donc informatif.
        """
        croyance = {d: 1.0 / self.nb_door for d in range(self.nb_door)}
        restantes = set(range(self.nb_door))

        for (choisie, retiree) in historique:
            mise_a_jour = {}
            for gagnante, probabilite in croyance.items():
                if probabilite == 0.0:
                    continue
                candidats = restantes - {choisie, gagnante}
                if retiree in candidats:
                    mise_a_jour[gagnante] = probabilite / len(candidats)
            total = sum(mise_a_jour.values())
            croyance = {d: p / total for d, p in mise_a_jour.items()}
            restantes.discard(retiree)

        return croyance

    # ------------------------------------------------------- interface de jeu

    def reset(self):
        self.winning_door = random.randrange(self.nb_door)
        self.historique = ()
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
            self.historique = self.historique + ((action, deleted),)
            return

        self.done = True
        self._score += 1.0 if self.chosen_door == self.winning_door else 0.0

    def is_game_over(self) -> bool:
        return self.done

    def current_state(self) -> int:
        if self.done:
            return self._terminal
        return self._identifiant[self.historique]

    def available_actions(self) -> List[int]:
        return [] if self.done else list(self.remaining_doors)

    def score(self) -> float:
        return self._score

    def maximum_states_count(self) -> int:
        return self._terminal + 1

    def maximum_actions_count(self) -> int:
        return self.nb_door

    def pretty_print(self):
        etiquettes = []
        for d in range(self.nb_door):
            if d in self.deleted_doors:
                etiquettes.append("X")
            elif d == self.chosen_door:
                etiquettes.append("[?]")
            else:
                etiquettes.append(" ? ")
        print(" ".join(etiquettes))

    # --- modele de l'environnement, utilise par la programmation dynamique ---

    def num_states(self) -> int:
        return self.maximum_states_count()

    def is_terminal_state(self, state: int) -> bool:
        return state >= self._terminal

    def get_available_actions_for_state(self, state: int) -> List[int]:
        if self.is_terminal_state(state):
            return []
        return self._restantes(self._historiques[state])

    def get_transitions(self, state: int, action: int) -> List[Tuple[int, float, float]]:
        if self.is_terminal_state(state):
            return []

        historique = self._historiques[state]
        restantes = self._restantes(historique)
        if action not in restantes:
            return []

        croyance = self._croyance(historique)

        # dernier choix : la porte s'ouvre, la partie se termine
        if len(historique) == self.nb_door - 2:
            p_gagne = croyance.get(action, 0.0)
            return [(self._terminal, p_gagne, 1.0),
                    (self._terminal, 1.0 - p_gagne, 0.0)]

        # sinon le presentateur retire une porte perdante non choisie
        transitions = {}
        for gagnante, probabilite in croyance.items():
            candidats = [d for d in restantes if d != action and d != gagnante]
            if not candidats:
                continue
            for retiree in candidats:
                suivant = self._identifiant[historique + ((action, retiree),)]
                transitions[suivant] = (transitions.get(suivant, 0.0)
                                        + probabilite / len(candidats))

        return [(suivant, p, 0.0) for suivant, p in transitions.items()]
