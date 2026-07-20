import numpy as np
import random
import environments


def main():
    env = environments.MontyHall2()

    for algo in ["policy_iteration", "value_iteration"]:
        agent = DynamicProgramming(env, algo=algo)
        agent.solve(gamma=0.9)
        print(algo)
        print(agent._V)
        print(agent._policy)
        print()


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


if __name__ == "__main__":
    main()