
import sys
import threading

import pygame

import rendu
from env import line_search, grid_search, two_round_rock_paper_scissor, monty_hall
from model.dynamic_programming import DynamicProgramming
from model.monte_carlo import MonteCarlo
from model.q_model import QModel

LARGEUR, HAUTEUR = 1200, 680

ENVS = [
    ("Line World", lambda: line_search.LineWorldEnv(7)),
    ("Grid World", lambda: grid_search.GridWorldEnv()),
    ("Rock Paper Scissors", lambda: two_round_rock_paper_scissor.TwoRockPaperScissorEnv()),
    ("Monty Hall 3", lambda: monty_hall.MontyHallEnv(3)),
    ("Monty Hall 5", lambda: monty_hall.MontyHallEnv(5)),
]

MODELES = [
    ("Jouer moi-meme", None, None),
    ("Monte Carlo - Exploring Starts", "mc", "ES"),
    ("Monte Carlo - on-policy", "mc", "on-policy"),
    ("Monte Carlo - off-policy", "mc", "off-policy"),
    ("Prog. dynamique - policy iteration", "dp", "policy_iteration"),
    ("Prog. dynamique - value iteration", "dp", "value_iteration"),
    ("SARSA", "q", "sarsa"),
    ("Q-learning", "q", "q_learning"),
    ("Dyna-Q", "q", "dyna_q"),
]

EPISODES = 50_000
GAMMA_DP = 0.99
THETA = 0.001

REGLAGES_Q = {
    "Line World": dict(steps_count=50_000, gamma=0.99, epsilon=0.1, alpha=0.1),
    "Grid World": dict(steps_count=500_000, gamma=0.99, epsilon=0.1, alpha=0.1),
    "Rock Paper Scissors": dict(steps_count=100_000, gamma=0.99, epsilon=0.1, alpha=0.1),
    "Monty Hall 3": dict(steps_count=1_000_000, gamma=0.99, epsilon=0.1, alpha=0.1),
    "Monty Hall 5": dict(steps_count=1_000_000, gamma=0.9, epsilon=0.1, alpha=0.01),
}


# ------------------------------------------------------------- entrainements

class EntrainementMC:
    """Monte Carlo, par paquets d'episodes. L'agent garde son Q entre les appels."""

    pilotable = True                           # pause et vitesse disponibles

    def interrompre(self):
        pass

    def __init__(self, env, mode):
        self.env = env
        self.agent = MonteCarlo(env.maximum_states_count(), env.maximum_actions_count(), mode)
        self.titre = f"Monte Carlo - {mode}"
        self.historique = []
        self.faits = 0
        self.lot = 200

    def avancer(self):
        paquet = min(self.lot, EPISODES - self.faits)
        self.agent.train(self.env, num_episodes=paquet, max_steps=500,
                         cumulated_reward_per_episode=self.historique)
        self.faits += paquet
        return self.faits >= EPISODES

    def progression(self):
        return self.faits / EPISODES

    def infos(self):
        recent = "-"
        if len(self.historique) > 1000:
            recent = f"{(self.historique[-1] - self.historique[-1001]) / 1000:+.3f}"
        return [
            ("episodes", f"{self.faits} / {EPISODES}"),
            ("reward cumule", f"{self.agent._score:+.0f}"),
            ("reward / episode (1000 derniers)", recent),
            ("episodes par image", str(self.lot)),
        ]


class EntrainementDP:
    """Programmation dynamique, un balayage a la fois."""

    pilotable = True

    def interrompre(self):
        pass

    def __init__(self, env, algo):
        self.env = env
        self.agent = DynamicProgramming(env, algo=algo)
        self.algo = algo
        self.titre = f"Programmation dynamique - {algo}"
        env.reset()
        self.etat_initial = env.current_state()
        self.historique = []
        self.balayages = 0
        self.ameliorations = 0
        self.ecart = float("inf")
        self.lot = 1

    def _un_balayage(self):
        ancien = self.agent._V.copy()
        self.agent.sweep(GAMMA_DP)
        self.balayages += 1
        self.ecart = float(abs(self.agent._V - ancien).max())
        self.historique.append(float(self.agent._V[self.etat_initial]))

        if self.ecart >= THETA:
            return False

        # la politique n'a le droit de changer qu'une fois l'evaluation stabilisee
        change = self.agent.improve_policy(GAMMA_DP)
        self.ameliorations += 1
        return self.algo == "value_iteration" or not change

    def avancer(self):
        for _ in range(self.lot):
            if self._un_balayage():
                return True
        return False

    def progression(self):
        return None      # on ne connait pas le nombre de balayages a l'avance

    def infos(self):
        return [
            ("balayages", str(self.balayages)),
            ("V(etat initial)", f"{self.agent._V[self.etat_initial]:+.4f}"),
            ("plus gros changement", f"{self.ecart:.5f}  (seuil {THETA})"),
            ("ameliorations de politique", str(self.ameliorations)),
        ]


class _Arret(Exception):
    """Sert a sortir d'un algorithme de q_model quand on appuie sur Echap."""


class _Sonde(list):
    """Liste passee en cumulated_reward_per_step aux algorithmes de q_model.

    Ces algorithmes ne rendent la main qu'a la fin : un seul appel joue les
    50 000 a 1 000 000 de pas d'un coup. On les lance donc dans un fil separe,
    et cette liste sert de fenetre sur ce qui s'y passe -- ils y ajoutent le
    reward cumule a chaque pas.

    Au premier ajout on recupere au passage leur table Q. numpy la modifie
    toujours sur place (Q[s, a] = ...), donc garder la reference suffit a
    afficher la politique en direct, sans rien changer a q_model.
    """

    def __init__(self):
        super().__init__()
        self.Q = None
        self.stop = False

    def append(self, valeur):
        if self.stop:
            raise _Arret
        if self.Q is None:
            self.Q = sys._getframe(1).f_locals.get("Q")
        super().append(valeur)


class EntrainementQ:
    """SARSA, Q-learning et Dyna-Q, tels quels, dans un fil separe."""

    TITRES = {"sarsa": "SARSA", "q_learning": "Q-learning", "dyna_q": "Dyna-Q"}
    pilotable = False                          # un seul appel bloquant, rien a regler

    def __init__(self, env, nom_env, algo):
        self.env = env
        self.titre = self.TITRES[algo]
        self.reglages = dict(REGLAGES_Q[nom_env])
        self.total = self.reglages.pop("steps_count")
        self.historique = _Sonde()
        self.agent = self                      # rendu lit self._Q
        self.termine = False
        self.lot = 0                           # la vitesse ne se pilote pas ici

        methode = getattr(QModel(), algo)
        if algo == "dyna_q":
            self.reglages["n_planning_steps"] = 5
            self.titre += "  (5 etapes de planification par pas)"

        def executer():
            try:
                methode(env, steps_count=self.total,
                        cumulated_reward_per_step=self.historique, **self.reglages)
            except _Arret:
                pass
            finally:
                self.termine = True

        self.fil = threading.Thread(target=executer, daemon=True)
        self.fil.start()

    @property
    def _Q(self):
        return self.historique.Q

    def interrompre(self):
        self.historique.stop = True

    def avancer(self):
        return self.termine

    def progression(self):
        return None                            # on affiche la courbe, pas une barre

    def infos(self):
        faits = len(self.historique)
        recent = "-"
        if faits > 1000:
            recent = f"{(self.historique[-1] - self.historique[-1001]) / 1000:+.4f}"
        return [
            ("pas", f"{faits} / {self.total}"),
            ("reward cumule", f"{self.historique[-1]:+.0f}" if faits else "-"),
            ("reward / pas (1000 derniers)", recent),
            ("reglages", f"gamma={self.reglages['gamma']} eps={self.reglages['epsilon']}"
                         f" alpha={self.reglages['alpha']}"),
        ]


# ------------------------------------------------------------------- ecrans

def ecran_menu(ecran, polices, titre, choix, aide):
    rendu.texte(ecran, polices["titre"], titre, LARGEUR // 2, 80, rendu.ENCRE, True)
    y = 165
    for i, libelle in enumerate(choix):
        rendu.texte(ecran, polices["normal"], f"{i + 1}", LARGEUR // 2 - 260, y, rendu.BLEU)
        rendu.texte(ecran, polices["normal"], libelle, LARGEUR // 2 - 210, y)
        y += 42
    rendu.texte(ecran, polices["petit"], aide, LARGEUR // 2, HAUTEUR - 50, rendu.DOUX, True)


def ecran_jeu(ecran, polices, env, derniere_recompense):
    rendu.texte(ecran, polices["titre"], rendu.nom_env(env), LARGEUR // 2, 60,
                rendu.ENCRE, True)
    rendu.dessiner(env, ecran, polices["normal"], pygame.Rect(0, 110, LARGEUR, 380))


    y = HAUTEUR - 170
    if env.is_game_over():
        rendu.texte(ecran, polices["normal"], "partie terminee", LARGEUR // 2, y,
                    rendu.ORANGE, True)
    else:
        actions = [int(a) for a in env.available_actions()]
        legende = "    ".join(f"{i + 1}: {rendu.nom_action(env, a)}"
                              for i, a in enumerate(actions))
        rendu.texte(ecran, polices["normal"], legende, LARGEUR // 2, y, rendu.ENCRE, True)

    recompense = f"{derniere_recompense:+.1f}" if derniere_recompense is not None else "-"
    rendu.texte(ecran, polices["normal"],
                f"derniere recompense {recompense}      score {env.score():+.1f}",
                LARGEUR // 2, y + 46, rendu.DOUX, True)
    rendu.texte(ecran, polices["petit"], "R : rejouer      Echap : retour au menu",
                LARGEUR // 2, HAUTEUR - 46, rendu.DOUX, True)


def ecran_entrainement(ecran, polices, entrainement, env, en_pause):
    rendu.texte(ecran, polices["titre"], f"{rendu.nom_env(env)}", LARGEUR // 2, 46,
                rendu.ENCRE, True)
    rendu.texte(ecran, polices["normal"], entrainement.titre, LARGEUR // 2, 84,
                rendu.ORANGE, True)

    rendu.dessiner(env, ecran, polices["normal"], pygame.Rect(0, 110, LARGEUR, 300),
                   agent=entrainement.agent)

    y = 428
    for libelle, valeur in entrainement.infos():
        rendu.texte(ecran, polices["normal"], libelle, 130, y, rendu.DOUX)
        rendu.texte(ecran, polices["normal"], valeur, 610, y, rendu.ENCRE)
        y += 28

    avancement = entrainement.progression()
    if avancement is not None:
        barre = pygame.Rect(130, HAUTEUR - 128, LARGEUR - 260, 12)
        pygame.draw.rect(ecran, rendu.PANNEAU, barre, border_radius=6)
        rempli = barre.copy()
        rempli.width = int(barre.width * avancement)
        pygame.draw.rect(ecran, rendu.BLEU, rempli, border_radius=6)
    else:
        rendu.courbe(ecran, entrainement.historique,
                     pygame.Rect(130, HAUTEUR - 140, LARGEUR - 260, 40))

    etat = "EN PAUSE" if en_pause else "en cours"
    rendu.texte(ecran, polices["petit"], etat, LARGEUR // 2, HAUTEUR - 84,
                rendu.ORANGE if en_pause else rendu.DOUX, True)
    aide = ("Espace : pause      + / - : vitesse      Echap : interrompre"
            if entrainement.pilotable else "Echap : interrompre")
    rendu.texte(ecran, polices["petit"], aide, LARGEUR // 2, HAUTEUR - 50,
                rendu.DOUX, True)


def ecran_fin(ecran, polices, entrainement, env, interrompu):
    titre = "ENTRAINEMENT INTERROMPU" if interrompu else "ENTRAINEMENT TERMINE"
    rendu.texte(ecran, polices["titre"], titre, LARGEUR // 2, 120,
                rendu.ORANGE if interrompu else rendu.VERT, True)
    rendu.texte(ecran, polices["normal"], f"{rendu.nom_env(env)}  -  {entrainement.titre}",
                LARGEUR // 2, 180, rendu.DOUX, True)

    y = 270
    for libelle, valeur in entrainement.infos():
        rendu.texte(ecran, polices["normal"], libelle, 200, y, rendu.DOUX)
        rendu.texte(ecran, polices["normal"], valeur, 680, y, rendu.ENCRE)
        y += 38

    rendu.texte(ecran, polices["petit"],
                "Echap : retour au menu      Q : quitter",
                LARGEUR // 2, HAUTEUR - 70, rendu.DOUX, True)


# --------------------------------------------------------------------- main

def main():
    pygame.init()
    ecran = pygame.display.set_mode((LARGEUR, HAUTEUR))
    ecran.fill(rendu.ORANGE)
    pygame.display.set_caption("Deep Reinforcement Learning - environnements et modeles")
    polices = {
        "titre": pygame.font.SysFont("consolas", 30, bold=True),
        "normal": pygame.font.SysFont("consolas", 21),
        "petit": pygame.font.SysFont("consolas", 17),
    }
    horloge = pygame.time.Clock()

    page = "menu_env"
    env = None
    fabrique = None
    nom_env = None
    entrainement = None
    derniere_recompense = None
    en_pause = False
    interrompu = False
    tourne = True

    while tourne:
        for evenement in pygame.event.get():
            if evenement.type == pygame.QUIT:
                tourne = False
            elif evenement.type != pygame.KEYDOWN:
                continue

            touche = evenement.key
            chiffre = touche - pygame.K_1 if pygame.K_1 <= touche <= pygame.K_9 else None

            if page == "menu_env":
                if touche == pygame.K_ESCAPE:
                    tourne = False
                elif chiffre is not None and chiffre < len(ENVS):
                    nom_env, fabrique = ENVS[chiffre]
                    page = "menu_modele"

            elif page == "menu_modele":
                if touche == pygame.K_ESCAPE:
                    page = "menu_env"
                elif chiffre is not None and chiffre < len(MODELES):
                    _, famille, parametre = MODELES[chiffre]
                    env = fabrique()
                    env.reset()
                    if famille is None:
                        derniere_recompense = None
                        page = "jeu"
                    else:
                        if famille == "mc":
                            entrainement = EntrainementMC(env, parametre)
                        elif famille == "dp":
                            entrainement = EntrainementDP(env, parametre)
                        else:
                            entrainement = EntrainementQ(env, nom_env, parametre)
                        en_pause = False
                        interrompu = False
                        page = "entrainement"

            elif page == "jeu":
                if touche == pygame.K_ESCAPE:
                    page = "menu_env"
                elif touche == pygame.K_r:
                    env.reset()
                    derniere_recompense = None
                elif chiffre is not None and not env.is_game_over():
                    actions = [int(a) for a in env.available_actions()]
                    if chiffre < len(actions):
                        # les env exposent un score cumule, pas une recompense
                        avant = env.score()
                        env.step(actions[chiffre])
                        derniere_recompense = env.score() - avant

            elif page == "entrainement":
                if touche == pygame.K_ESCAPE:
                    entrainement.interrompre()
                    interrompu = True
                    page = "fin"
                elif not entrainement.pilotable:
                    pass                       # q_model tourne d'un bloc dans son fil
                elif touche == pygame.K_SPACE:
                    en_pause = not en_pause
                elif touche in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    entrainement.lot = min(entrainement.lot * 2, 5000)
                elif touche in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    entrainement.lot = max(entrainement.lot // 2, 1)

            elif page == "fin":
                if touche == pygame.K_q:
                    tourne = False
                else:
                    entrainement.interrompre()   # au cas ou le fil tourne encore
                    entrainement = None
                    env = None
                    page = "menu_env"

        if page == "entrainement" and not en_pause and entrainement.avancer():
            page = "fin"

        ecran.fill(rendu.FOND)
        if page == "menu_env":
            ecran_menu(ecran, polices, "Choisir un environnement",
                       [nom for nom, _ in ENVS], "Echap : quitter")
        elif page == "menu_modele":
            ecran_menu(ecran, polices, "Jouer, ou regarder un modele apprendre",
                       [libelle for libelle, _, _ in MODELES], "Echap : retour")
        elif page == "jeu":
            ecran_jeu(ecran, polices, env, derniere_recompense)
        elif page == "entrainement":
            ecran_entrainement(ecran, polices, entrainement, env, en_pause)
        elif page == "fin":
            ecran_fin(ecran, polices, entrainement, env, interrompu)

        pygame.display.flip()
        horloge.tick(30)

    pygame.quit()


if __name__ == "__main__":
    main()
