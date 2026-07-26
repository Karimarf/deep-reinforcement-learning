import os
import time

import matplotlib.pyplot as plt
import numpy as np

from env import line_search, grid_search, two_round_rock_paper_scissor, monty_hall
from secret_envs_wrapper import SecretEnv0, SecretEnv1, SecretEnv2, SecretEnv3, cache_dir

ALGOS = ["policy_iteration", "value_iteration"]


class DynamicProgramming:
    def __init__(self, env, algo: str):
        self._env = env
        self._V = np.zeros(env.num_states())
        self._policy = np.zeros(env.num_states(), dtype=int)
        for s in range(env.num_states()):
            actions = env.get_available_actions_for_state(s)
            if actions:
                self._policy[s] = actions[0]
        self.algo = algo

    def compute_state_value(self, s, gamma):
        a = self._policy[s]
        transitions = self._env.get_transitions(s, a)
        new_value = 0
        for (next_state, prob, reward) in transitions:
            new_value += prob * (reward + gamma * self._V[next_state])
        return new_value

    def compute_action_value(self, s, a, gamma):
        transitions = self._env.get_transitions(s, a)
        action_value = 0
        for (next_state, prob, reward) in transitions:
            action_value += prob * (reward + gamma * self._V[next_state])
        return action_value

    def sweep(self, gamma):
        new_V = np.zeros(self._V.shape)
        for s in range(self._env.num_states()):
            if self._env.is_terminal_state(s):
                new_V[s] = 0.0
            elif self.algo == "policy_iteration":
                new_V[s] = self.compute_state_value(s, gamma)
            else:
                actions = self._env.get_available_actions_for_state(s)
                new_V[s] = max(self.compute_action_value(s, a, gamma) for a in actions)
        self._V = new_V

    def run(self, gamma, theta=0.001):
        while True:
            old_V = self._V.copy()
            self.sweep(gamma)
            diff = np.max(np.abs(self._V - old_V))
            if diff < theta:
                break

    def improve_policy(self, gamma):
        policy_changed = False
        for s in range(self._env.num_states()):
            if self._env.is_terminal_state(s):
                continue
            actions = self._env.get_available_actions_for_state(s)
            old_action = self._policy[s]
            action_values = [self.compute_action_value(s, a, gamma) for a in actions]
            best_index = np.argmax(action_values)
            self._policy[s] = actions[best_index]
            if self._policy[s] != old_action:
                policy_changed = True
        return policy_changed

    def solve(self, gamma):
        if self.algo == "policy_iteration":
            while True:
                self.run(gamma)
                changed = self.improve_policy(gamma)
                if not changed:
                    break
        else:
            self.run(gamma)
            self.improve_policy(gamma)


def test(gamma: float = 0.9, exploration_episodes: int = 5_000,
         scan_budget_seconds: float = 120.0):
    """Les secret envs n'exposent pas leurs transitions mais un oracle scalaire
    p(s, a, s', r). Leur modele est donc construit avant resolution, par
    exploration puis confirmation (cf. SecretEnvModel). exploration_episodes et
    scan_budget_seconds bornent ce cout : un env dont le modele ne se complete
    pas dans ce budget est ecarte plutot que resolu avec des valeurs fausses.
    """
    envs = [
        ("Line World", line_search.LineWorldEnv(7)),
        ("Grid World", grid_search.GridWorldEnv()),
        ("RPS", two_round_rock_paper_scissor.TwoRockPaperScissorEnv()),
        ("Monty Hall 3", monty_hall.MontyHallEnv(3)),
    ]

    for numero, classe in enumerate((SecretEnv0, SecretEnv1, SecretEnv2, SecretEnv3)):
        nom = f"Secret Env {numero}"
        print(f"{nom} : construction du modele depuis l'oracle p()")
        env = classe()
        start_time = time.perf_counter()
        complet = env.build_model(exploration_episodes=exploration_episodes,
                                  scan_budget_seconds=scan_budget_seconds,
                                  cache_path=os.path.join(cache_dir, f"secret_env_{numero}_model.npz"))
        print(f"    {time.perf_counter() - start_time:.1f}s")
        if complet:
            envs.append((nom, env))
        else:
            print(f"    {nom} ecarte : sans modele complet la programmation dynamique")
            print(f"    renverrait des valeurs fausses")

    all_time = {algo: [] for algo in ALGOS}
    resolus = []

    for env_name, env in envs:
        print(env_name)
        resolus.append((env_name, env))
        for algo in ALGOS:
            agent = DynamicProgramming(env, algo=algo)

            start_time = time.perf_counter()
            agent.solve(gamma=gamma)
            end_time = time.perf_counter()

            print(algo)
            if env.num_states() <= 30:
                print(agent._V)
                print(agent._policy)
            else:
                print(f"  V(etat initial) = {agent._V[0]:.4f}   V max = {agent._V.max():.4f}")
            print(f"{env_name} in :{end_time - start_time}")
            all_time[algo].append(end_time - start_time)

    print()
    print("Monty Hall 5 est absent : l'etat (masque, porte_choisie) n'est pas markovien")
    print("des que l'agent peut changer plusieurs fois de porte, un modele construit")
    print("dessus donnerait des valeurs fausses.")

    plot_time(resolus, all_time)
    plt.show()


def plot_time(envs, all_time):
    # des barres et pas des lignes : l'axe des env est categoriel
    env_names = [env_name for env_name, _ in envs]
    x = np.arange(len(env_names))
    width = 0.8 / len(ALGOS)

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, algo in enumerate(ALGOS):
        offset = (i - (len(ALGOS) - 1) / 2) * width
        ax.bar(x + offset, all_time[algo], width, label=algo)

    ax.set_xticks(x)
    ax.set_xticklabels(env_names, rotation=30, ha="right")
    ax.set_ylabel("Temps (s, echelle log)")
    ax.set_yscale("log")
    ax.set_title("Temps de resolution par environnement")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()


if __name__ == "__main__":
    test()