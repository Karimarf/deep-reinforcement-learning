import random
import time

import matplotlib.pyplot as plt
import numpy as np

from env import line_search, grid_search, two_round_rock_paper_scissor, monty_hall
from env.model_free_env import ModelFreeEnv
from secret_envs_wrapper import SecretEnv0, SecretEnv1, SecretEnv2, SecretEnv3

MODES = ["ES", "on-policy", "off-policy"]
# styles distincts : sur certains env les 3 courbes se superposent exactement
LINE_STYLES = ["-", "--", ":"]


class MonteCarlo:
    def __init__(self, num_states: int, num_actions: int, mode: str):
        self._score = 0
        self._Q = np.random.uniform(-0.01, 0.01, (num_states, num_actions))
        self._N = np.zeros((num_states, num_actions))
        self._C = np.zeros((num_states, num_actions))  # off-policy
        self.mode = mode

    @staticmethod
    def available_actions(env: ModelFreeEnv) -> list[int]:
        # les secret envs renvoient un ndarray de size_t, on normalise en list[int]
        return [int(a) for a in env.available_actions()]

    def random_action(self, available_actions: list[int]) -> int:
        return random.choice(available_actions)

    def play_episode(self, env: ModelFreeEnv, epsilon: float, epsilon_es_residual: float, max_steps: int,
                     cumulated_reward_per_step=None):
        env.reset()
        episode = []
        first_step = True
        steps = 0

        while not env.is_game_over() and steps < max_steps:
            state = env.current_state()
            actions = self.available_actions(env)
            if not actions:
                break

            if self.mode == "ES":
                if first_step:
                    action = self.random_action(actions)
                    first_step = False
                else:
                    action = self.choose_action(state, actions, epsilon=epsilon_es_residual)
            else:
                action = self.choose_action(state, actions, epsilon)

            # les env de env/ ne renvoient pas la recompense, on la deduit du score
            previous_score = env.score()
            env.step(action)
            reward = env.score() - previous_score

            episode.append((state, action, reward))
            steps += 1

            self._score += reward
            if cumulated_reward_per_step is not None:
                cumulated_reward_per_step.append(self._score)

        return episode

    def train(self, env: ModelFreeEnv, num_episodes: int = 1000, max_steps: int = 500, gamma: float = 0.99999,
              epsilon: float = 0.1, epsilon_es_residual: float = 0.02,
              cumulated_reward_per_step=None, cumulated_reward_per_episode=None) -> np.ndarray:
        # epsilon_es_residual : petite dose d'exploration en ES pour eviter les cycles infinis
        for _ in range(num_episodes):
            episode = self.play_episode(env, epsilon, epsilon_es_residual, max_steps, cumulated_reward_per_step)
            returns = self.gt(episode, gamma)
            self.update(returns, epsilon)

            # par episode : les 3 modes ont le meme nombre de points, donc des courbes comparables
            if cumulated_reward_per_episode is not None:
                cumulated_reward_per_episode.append(self._score)

        return self._Q

    def gt(self, episode, gamma=0.99999):
        G = 0
        returns = []
        for (s, a, r) in reversed(episode):
            G = r + gamma * G
            returns.append((s, a, G))
        return returns

    def update(self, returns, epsilon):
        if self.mode == "ES" or self.mode == "on-policy":
            for (s, a, G) in returns:
                self._N[s, a] += 1
                self._Q[s, a] = self._Q[s, a] + (1 / self._N[s, a]) * (G - self._Q[s, a])
        else:
            n = self._Q.shape[1]
            W = 1
            for (s, a, G) in returns:
                # on met Q a jour AVANT de comparer a la politique cible (Sutton & Barto 5.7) :
                # tester d'abord revenait a sortir de la boucle sans jamais rien apprendre
                self._C[s, a] += W
                self._Q[s, a] = self._Q[s, a] + (W / self._C[s, a]) * (G - self._Q[s, a])

                greedy_action = np.argmax(self._Q[s])
                if a != greedy_action:
                    break

                W = W * (1 / self.behavior_prob(s, a, n, epsilon))

    def behavior_prob(self, s, a, n, epsilon):
        greedy_action = np.argmax(self._Q[s])
        if a == greedy_action:
            return (1 - epsilon) + epsilon / n
        else:
            return epsilon / n

    def choose_action(self, state, available_actions, epsilon):
        if random.random() < epsilon:
            return random.choice(available_actions)
        else:
            q_values = [self._Q[state, a] for a in available_actions]
            best_index = np.argmax(q_values)
            return available_actions[best_index]


def test(num_episodes: int = 10000, max_steps: int = 500):
    envs = [
        ("Line World", line_search.LineWorldEnv(7)),
        ("Grid World", grid_search.GridWorldEnv()),
        ("RPS", two_round_rock_paper_scissor.TwoRockPaperScissorEnv()),
        ("Monty Hall 3", monty_hall.MontyHallEnv(3)),
        ("Monty Hall 5", monty_hall.MontyHallEnv(5)),
        ("Secret Env 0", SecretEnv0()),
        ("Secret Env 1", SecretEnv1()),
        ("Secret Env 2", SecretEnv2()),
        ("Secret Env 3", SecretEnv3()),
    ]

    all_time = {mode: [] for mode in MODES}
    all_cumulated_reward = {}

    for env_name, env in envs:
        print(env_name)
        for mode in MODES:
            agent = MonteCarlo(env.maximum_states_count(), env.maximum_actions_count(), mode)
            cumulated_reward_per_episode = []

            start_time = time.time()
            Q_result = agent.train(env, num_episodes=num_episodes, max_steps=max_steps,
                                   cumulated_reward_per_episode=cumulated_reward_per_episode)
            end_time = time.time()

            print(mode)
            print(Q_result)
            print(f"{env_name} in :{end_time - start_time}")
            all_time[mode].append(end_time - start_time)
            all_cumulated_reward[(env_name, mode)] = cumulated_reward_per_episode

    plot_time(envs, all_time)
    plot_cumulated_reward(envs, all_cumulated_reward)
    plt.show()


def plot_time(envs, all_time):
    # des barres et pas des lignes : l'axe des env est categoriel
    # echelle log : de 0.01s (RPS) a plusieurs secondes (secret envs)
    env_names = [env_name for env_name, _ in envs]
    x = np.arange(len(env_names))
    width = 0.8 / len(MODES)

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, mode in enumerate(MODES):
        offset = (i - (len(MODES) - 1) / 2) * width
        ax.bar(x + offset, all_time[mode], width, label=mode)

    ax.set_xticks(x)
    ax.set_xticklabels(env_names, rotation=30, ha="right")
    ax.set_ylabel("Temps (s, echelle log)")
    ax.set_yscale("log")
    ax.set_title("Temps d'entrainement par environnement")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()


def plot_cumulated_reward(envs, all_cumulated_reward):
    # une grille au lieu d'une fenetre bloquante par env : tout est visible d'un coup
    cols = 3
    rows = (len(envs) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(14, 3 * rows), sharex=True, squeeze=False)

    for ax, (env_name, _) in zip(axes.flat, envs):
        for i, mode in enumerate(MODES):
            ax.plot(all_cumulated_reward[(env_name, mode)], label=mode,
                    linestyle=LINE_STYLES[i % len(LINE_STYLES)], linewidth=1.4)
        ax.set_title(env_name)
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.grid(alpha=0.3)

    for ax in axes.flat[len(envs):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Episode")
    for ax in axes[:, 0]:
        ax.set_ylabel("Reward cumule")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle("Reward cumule par episode")
    fig.legend(handles, labels, loc="upper center", ncol=len(MODES), bbox_to_anchor=(0.5, 0.955))
    fig.tight_layout(rect=(0, 0, 1, 0.92))


if __name__ == "__main__":
    test()
