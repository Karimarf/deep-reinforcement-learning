
import numpy as np
import pygame

from env import line_search, grid_search, two_round_rock_paper_scissor, monty_hall

FOND = (26, 26, 25)
PANNEAU = (36, 36, 34)
ENCRE = (236, 236, 234)
DOUX = (163, 163, 157)
GRILLE = (58, 58, 56)
BLEU = (57, 135, 229)
ORANGE = (217, 89, 38)
VERT = (25, 158, 112)
ROUGE = (200, 60, 50)

# les numeros d'action n'ont pas le meme sens d'un env a l'autre
FLECHES_LINE = {0: "<", 1: ">"}
FLECHES_GRID = {0: "^", 1: "v", 2: "<", 3: ">"}

NOMS = {
    "line": {0: "gauche", 1: "droite"},
    "grid": {0: "haut", 1: "bas", 2: "gauche", 3: "droite"},
    "rps": {0: "pierre", 1: "feuille", 2: "ciseaux"},
}


def nom_env(env) -> str:
    if isinstance(env, line_search.LineWorldEnv):
        return "Line World"
    if isinstance(env, grid_search.GridWorldEnv):
        return "Grid World"
    if isinstance(env, two_round_rock_paper_scissor.TwoRockPaperScissorEnv):
        return "Rock Paper Scissors"
    if isinstance(env, monty_hall.MontyHallEnv):
        return f"Monty Hall {env.nb_door}"
    return type(env).__name__


def nom_action(env, action: int) -> str:
    if isinstance(env, line_search.LineWorldEnv):
        return NOMS["line"][action]
    if isinstance(env, grid_search.GridWorldEnv):
        return NOMS["grid"][action]
    if isinstance(env, two_round_rock_paper_scissor.TwoRockPaperScissorEnv):
        return NOMS["rps"][action]
    if isinstance(env, monty_hall.MontyHallEnv):
        return f"porte {chr(65 + action)}"
    return str(action)


def texte(ecran, police, contenu, x, y, couleur=ENCRE, centre=False):
    image = police.render(contenu, True, couleur)
    zone = image.get_rect()
    if centre:
        zone.center = (x, y)
    else:
        zone.topleft = (x, y)
    ecran.blit(image, zone)
    return zone


def meilleure_action(agent, env, etat):
    """Action retenue et valeur associee, quel que soit l'algorithme."""
    if hasattr(agent, "_policy"):                       # programmation dynamique
        return int(agent._policy[etat]), float(agent._V[etat])

    table = getattr(agent, "_Q", None)                   # Monte Carlo, SARSA, ...
    actions = env.get_available_actions_for_state(etat)
    if table is None or not actions:
        return None, 0.0
    valeurs = [table[etat, a] for a in actions]
    indice = int(np.argmax(valeurs))
    return actions[indice], float(valeurs[indice])


# --------------------------------------------------------------- Line World

def _line_world(env, ecran, police, zone, agent):
    cote = min(78, (zone.width - 40) // env.num_cells)
    total = cote * env.num_cells
    x0 = zone.centerx - total // 2
    y0 = zone.centery - cote // 2

    for case in range(env.num_cells):
        rect = pygame.Rect(x0 + case * cote, y0, cote - 4, cote - 4)
        if case == 0:
            fond, bord = (70, 34, 30), ROUGE
        elif case == env.num_cells - 1:
            fond, bord = (24, 62, 48), VERT
        else:
            fond, bord = PANNEAU, GRILLE
        pygame.draw.rect(ecran, fond, rect, border_radius=6)
        pygame.draw.rect(ecran, bord, rect, 2, border_radius=6)

        if case == 0:
            texte(ecran, police, "-1", rect.centerx, rect.bottom - 14, ROUGE, True)
        elif case == env.num_cells - 1:
            texte(ecran, police, "+1", rect.centerx, rect.bottom - 14, VERT, True)

        if agent is not None and not env.is_terminal_state(case):
            action, _ = meilleure_action(agent, env, case)
            if action is not None:
                texte(ecran, police, FLECHES_LINE[action], rect.centerx, rect.centery,
                      BLEU, True)
        elif agent is None and case == env.agent_pos:
            pygame.draw.circle(ecran, BLEU, rect.center, cote // 4)

    if agent is None:
        texte(ecran, police, f"case {env.agent_pos}", zone.centerx, y0 + cote + 26,
              DOUX, True)
    else:
        texte(ecran, police, "fleches = action retenue par le modele",
              zone.centerx, y0 + cote + 26, DOUX, True)


# --------------------------------------------------------------- Grid World

def _grid_world(env, ecran, police, zone, agent):
    cote = min(72, (zone.height - 60) // env.rows)
    x0 = zone.centerx - (cote * env.cols) // 2
    y0 = zone.centery - (cote * env.rows) // 2

    for ligne in range(env.rows):
        for colonne in range(env.cols):
            rect = pygame.Rect(x0 + colonne * cote, y0 + ligne * cote, cote - 4, cote - 4)
            arrivee = (ligne, colonne) == (env.rows - 1, env.cols - 1)
            piege = (ligne, colonne) == (0, env.cols - 1)
            if arrivee:
                fond, bord = (24, 62, 48), VERT
            elif piege:
                fond, bord = (70, 34, 30), ROUGE
            else:
                fond, bord = PANNEAU, GRILLE
            pygame.draw.rect(ecran, fond, rect, border_radius=5)
            pygame.draw.rect(ecran, bord, rect, 2, border_radius=5)

            if arrivee:
                texte(ecran, police, "+1", rect.centerx, rect.centery, VERT, True)
            elif piege:
                texte(ecran, police, "-1", rect.centerx, rect.centery, ROUGE, True)
            elif agent is not None:
                etat = ligne * env.cols + colonne
                action, _ = meilleure_action(agent, env, etat)
                if action is not None:
                    texte(ecran, police, FLECHES_GRID[action], rect.centerx, rect.centery,
                          BLEU, True)

    if agent is None:
        ligne, colonne = env.agent_pos
        centre = (x0 + colonne * cote + cote // 2 - 2, y0 + ligne * cote + cote // 2 - 2)
        pygame.draw.circle(ecran, BLEU, centre, cote // 4)
    else:
        texte(ecran, police, "fleches = action retenue par le modele",
              zone.centerx, y0 + cote * env.rows + 22, DOUX, True)


# ------------------------------------------------------- Rock Paper Scissors

def _rps(env, ecran, police, zone, agent):
    if agent is not None:
        lignes = [("manche 1 (debut)", 0)]
        for premiere in range(3):
            lignes.append((f"manche 2, apres {NOMS['rps'][premiere]}", 1 + premiere))
        y = zone.top + 30
        texte(ecran, police, "Coup retenu par le modele", zone.centerx, y, ENCRE, True)
        y += 44
        for libelle, etat in lignes:
            action, valeur = meilleure_action(agent, env, etat)
            nom = NOMS["rps"][action] if action is not None else "-"
            texte(ecran, police, libelle, zone.centerx - 210, y, DOUX)
            texte(ecran, police, f"{nom:8s} ({valeur:+.2f})", zone.centerx + 60, y, BLEU)
            y += 36
        return

    y = zone.centery - 70
    texte(ecran, police, f"manche {min(env.nb_run + 1, 2)} / 2", zone.centerx, y,
          DOUX, True)
    y += 60
    for libelle, action, couleur in (("vous", env.agent_last_action, BLEU),
                                     ("adversaire", env.adversary_last_action, ORANGE)):
        nom = NOMS["rps"][action] if action is not None else "-"
        texte(ecran, police, libelle, zone.centerx - 170, y, DOUX)
        texte(ecran, police, nom, zone.centerx + 50, y, couleur)
        y += 44

    if env.nb_run == 1:
        texte(ecran, police, "en manche 2, l'adversaire rejoue VOTRE coup de la manche 1",
              zone.centerx, y + 24, DOUX, True)


# ---------------------------------------------------------------- Monty Hall

def _monty_hall(env, ecran, police, zone, agent):
    if agent is not None:
        _monty_hall_politique(env, ecran, police, zone, agent)
        return

    # chances que chaque porte encore en jeu soit la gagnante, sachant tout ce qui
    # s'est passe. Affichees pendant la partie ET apres l'ouverture : c'est la
    # seule facon de voir que la porte tenue reste a 1/N pendant que les autres montent.
    croyance = env._croyance(env.historique)

    largeur = min(92, (zone.width - 60) // env.nb_door)
    hauteur = int(largeur * 1.6)
    x0 = zone.centerx - (largeur * env.nb_door) // 2
    y0 = zone.centery - hauteur // 2 - 14

    for porte in range(env.nb_door):
        rect = pygame.Rect(x0 + porte * largeur, y0, largeur - 8, hauteur)
        retiree = porte in env.deleted_doors
        tenue = porte == env.chosen_door
        gagnante = env.done and porte == env.winning_door

        if retiree:
            fond, bord = (46, 46, 44), GRILLE
        elif gagnante:
            fond, bord = (24, 62, 48), VERT
        elif tenue:
            fond, bord = (28, 52, 84), BLEU
        else:
            fond, bord = PANNEAU, GRILLE
        pygame.draw.rect(ecran, fond, rect, border_radius=6)
        pygame.draw.rect(ecran, bord, rect, 3 if tenue else 2, border_radius=6)

        entete = chr(65 + porte) + (" $" if gagnante else "")
        texte(ecran, police, entete, rect.centerx, rect.top + 22,
              DOUX if retiree else ENCRE, True)

        if retiree:
            texte(ecran, police, "X", rect.centerx, rect.centery, ROUGE, True)
        else:
            part = croyance.get(porte, 0.0)
            couleur = VERT if gagnante else (BLEU if tenue else ENCRE)
            texte(ecran, police, f"{100 * part:.0f}%", rect.centerx, rect.centery,
                  couleur, True)

        if tenue:
            texte(ecran, police, "tenue", rect.centerx, rect.bottom - 20, BLEU, True)

    y = y0 + hauteur + 26
    texte(ecran, police, "% = chances que la porte soit la gagnante",
          zone.centerx, y, DOUX, True)

    if env.done:
        chances = croyance.get(env.chosen_door, 0.0)
        gagne = env.chosen_door == env.winning_door
        texte(ecran, police,
              f"porte {chr(65 + env.chosen_door)} ouverte : {100 * chances:.0f}% de"
              f" chances -> {'gagne' if gagne else 'perdu'}",
              zone.centerx, y + 32, VERT if gagne else ROUGE, True)
    else:
        reste = env.nb_door - 1 - env.nb_action_done
        texte(ecran, police, f"encore {reste} choix avant l'ouverture",
              zone.centerx, y + 32, DOUX, True)


def _monty_hall_politique(env, ecran, police, zone, agent):
    """Par tour de jeu : la politique garde-t-elle sa porte ou en change-t-elle ?"""
    par_tour = {}
    for etat in range(env.num_states()):
        if env.is_terminal_state(etat):
            continue
        historique = env._historiques[etat]
        if not historique:
            continue
        action, _ = meilleure_action(agent, env, etat)
        if action is None:
            continue
        par_tour.setdefault(len(historique), [0, 0])
        if action == historique[-1][0]:
            par_tour[len(historique)][0] += 1
        else:
            par_tour[len(historique)][1] += 1

    y = zone.top + 24
    texte(ecran, police, "Politique apprise, par tour de jeu", zone.centerx, y, ENCRE, True)
    y += 46
    texte(ecran, police, "tour", zone.centerx - 240, y, DOUX)
    texte(ecran, police, "garde sa porte", zone.centerx - 140, y, DOUX)
    texte(ecran, police, "change", zone.centerx + 130, y, DOUX)
    y += 34
    for tour in sorted(par_tour):
        garde, change = par_tour[tour]
        total = garde + change
        texte(ecran, police, str(tour), zone.centerx - 240, y, ENCRE)
        texte(ecran, police, f"{garde:5d} ({100*garde/total:3.0f}%)",
              zone.centerx - 140, y, ORANGE)
        texte(ecran, police, f"{change:5d} ({100*change/total:3.0f}%)",
              zone.centerx + 110, y, BLEU)
        y += 32

    y += 16
    texte(ecran, police, "la bonne strategie : garder jusqu'au dernier tour, puis changer",
          zone.centerx, y, DOUX, True)


# ------------------------------------------------------------------ aiguillage

def dessiner(env, ecran, police, zone, agent=None):
    """agent = None : on affiche la partie en cours. Sinon : la politique apprise."""
    if isinstance(env, line_search.LineWorldEnv):
        _line_world(env, ecran, police, zone, agent)
    elif isinstance(env, grid_search.GridWorldEnv):
        _grid_world(env, ecran, police, zone, agent)
    elif isinstance(env, two_round_rock_paper_scissor.TwoRockPaperScissorEnv):
        _rps(env, ecran, police, zone, agent)
    elif isinstance(env, monty_hall.MontyHallEnv):
        _monty_hall(env, ecran, police, zone, agent)


def courbe(ecran, valeurs, zone, couleur=BLEU):
    """Petite courbe de suivi, sous-echantillonnee a la largeur disponible."""
    pygame.draw.rect(ecran, PANNEAU, zone, border_radius=5)
    pygame.draw.rect(ecran, GRILLE, zone, 1, border_radius=5)
    if len(valeurs) < 2:
        return

    pas = max(1, len(valeurs) // zone.width)
    echantillon = valeurs[::pas]
    bas, haut = min(echantillon), max(echantillon)
    if haut - bas < 1e-9:
        haut = bas + 1.0

    points = []
    for i, valeur in enumerate(echantillon):
        x = zone.left + 4 + i * (zone.width - 8) / max(1, len(echantillon) - 1)
        y = zone.bottom - 4 - (valeur - bas) / (haut - bas) * (zone.height - 8)
        points.append((x, y))

    if bas < 0 < haut:
        y_zero = zone.bottom - 4 - (0 - bas) / (haut - bas) * (zone.height - 8)
        pygame.draw.line(ecran, GRILLE, (zone.left + 4, y_zero), (zone.right - 4, y_zero))
    pygame.draw.lines(ecran, couleur, False, points, 2)
