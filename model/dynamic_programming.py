import itertools
import time

import matplotlib.pyplot as plt
import numpy as np

from env import line_search, grid_search, two_round_rock_paper_scissor, monty_hall

ALGOS = ["policy_iteration", "value_iteration"]

STYLES = {
    "policy_iteration": {"color": "#4C8FE0", "linestyle": "-", "marker": "o"},
    "value_iteration": {"color": "#E2591B", "linestyle": "--", "marker": "o"},
}

GAMMAS = [0.5, 0.9, 0.99]
THETAS = [1e-2, 1e-3, 1e-6]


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
        self.history = [float(self._V[0])]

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
        self.history.append(float(self._V[0]))

    def run(self, gamma, theta=0.001, max_sweeps=10_000):
        for _ in range(max_sweeps):
            old_V = self._V.copy()
            self.sweep(gamma)
            if np.max(np.abs(self._V - old_V)) < theta:
                break

    def improve_policy(self, gamma):
        policy_changed = False
        for s in range(self._env.num_states()):
            if self._env.is_terminal_state(s):
                continue
            actions = self._env.get_available_actions_for_state(s)
            old_action = self._policy[s]
            action_values = [self.compute_action_value(s, a, gamma) for a in actions]
            best_index = int(np.argmax(action_values))
            self._policy[s] = actions[best_index]
            if self._policy[s] != old_action:
                policy_changed = True
        return policy_changed

    def solve(self, gamma, theta=0.001):
        if self.algo == "policy_iteration":
            while True:
                self.run(gamma, theta)
                if not self.improve_policy(gamma):
                    break
        else:
            self.run(gamma, theta)
            self.improve_policy(gamma)


import time

import matplotlib.pyplot as plt
import numpy as np

from env import line_search, grid_search, two_round_rock_paper_scissor, monty_hall

ALGOS = ["policy_iteration", "value_iteration"]

STYLES = {
    "policy_iteration": {"color": "#4C8FE0", "linestyle": "-", "marker": "o"},
    "value_iteration": {"color": "#E2591B", "linestyle": "--", "marker": "o"},
}

GAMMA = 0.999
THETA = 1e-6


def build_envs():
    """Les 5 environnements connus."""
    return [
        ("Line World", line_search.LineWorldEnv(7)),
        ("Grid World", grid_search.GridWorldEnv()),
        ("RPS", two_round_rock_paper_scissor.TwoRockPaperScissorEnv()),
        ("Monty Hall 3", monty_hall.MontyHallEnv(3)),
        ("Monty Hall 5", monty_hall.MontyHallEnv(5)),
    ]


def plot_convergence(results, gamma, theta):
    n = len(results)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4.5 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (env_name, histories) in zip(axes, results):
        for algo in ALGOS:
            h = histories[algo]
            ax.plot(range(len(h)), h, label=algo, linewidth=2, markersize=4,
                    **STYLES[algo])
        ax.set_title(env_name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Balayage")
        ax.set_ylabel("V(etat initial)")
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8)

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle(f"Convergence  |  gamma = {gamma}   theta = {theta:g}",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def plot_time(env_names, all_time, gamma, theta):
    x = np.arange(len(env_names))
    width = 0.8 / len(ALGOS)

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, algo in enumerate(ALGOS):
        offset = (i - (len(ALGOS) - 1) / 2) * width
        ax.bar(x + offset, all_time[algo], width, label=algo,
               color=STYLES[algo]["color"])

    ax.set_xticks(x)
    ax.set_xticklabels(env_names, rotation=30, ha="right")
    ax.set_ylabel("Temps (s, echelle log)")
    ax.set_yscale("log")
    ax.set_title(f"Temps de resolution  |  gamma = {gamma}   theta = {theta:g}")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def test(gamma=GAMMA, theta=THETA, dark=True, save=False, show_time=True):
    """Teste policy_iteration et value_iteration sur les 5 environnements."""
    if dark:
        plt.style.use("dark_background")

    envs = build_envs()
    env_names = [name for name, _ in envs]
    all_time = {algo: [] for algo in ALGOS}
    results = []

    print(f"\n########## gamma = {gamma}   theta = {theta:g} ##########")

    for env_name, env in envs:
        print(f"\n=== {env_name} ===")
        histories = {}

        for algo in ALGOS:
            agent = DynamicProgramming(env, algo=algo)

            start_time = time.perf_counter()
            agent.solve(gamma=gamma, theta=theta)
            elapsed = time.perf_counter() - start_time

            histories[algo] = agent.history
            all_time[algo].append(elapsed)

            print(f"-- {algo}")
            if env.num_states() <= 30:
                print("  V      =", np.round(agent._V, 4))
                print("  policy =", agent._policy)
            else:
                print(f"  V(etat initial) = {agent._V[0]:.4f}   V max = {agent._V.max():.4f}")
            print(f"  balayages = {len(agent.history) - 1}   temps = {elapsed:.4f}s")

        results.append((env_name, histories))

    tag = f"g{gamma}_t{theta:g}".replace(".", "")

    fig = plot_convergence(results, gamma, theta)
    if save:
        fig.savefig(f"convergence_{tag}.png", dpi=150)

    if show_time:
        fig = plot_time(env_names, all_time, gamma, theta)
        if save:
            fig.savefig(f"temps_{tag}.png", dpi=150)

    plt.show()
    return results, all_time


if __name__ == "__main__":
    test()