import numpy as np
import random
import environments


def main():
    env = environments.LineWorld()
    epsilon = 0.1
    epsilon_es_residual = 0.02  # petite dose d'exploration en ES pour éviter les cycles infinis
    num_episodes = 5000
    max_steps = 200

    for mode in ["ES", "on-policy", "off-policy"]:
        agent = MonteCarlo(env.num_states(), env.num_actions(), mode=mode)

        for episode_num in range(num_episodes):
            env.reset()
            episode = []
            first_step = True
            steps = 0

            while not env.is_game_over() and steps < max_steps:
                state = env.state_id()
                actions = env.available_actions()

                if agent.mode == "ES":
                    if first_step:
                        action = agent.random_action(actions)
                        first_step = False
                    else:
                        action = agent.choose_action(state, actions, epsilon=epsilon_es_residual)
                else:
                    action = agent.choose_action(state, actions, epsilon)

                reward = env.step(action)
                episode.append((state, action, reward))
                steps += 1

            returns = agent.gt(episode)
            agent.update(returns, epsilon)

        print(mode)
        print(agent._Q)



class MonteCarlo:
    def __init__(self, num_states: int, num_actions: int, mode: str):
        self._score = 0
        self._Q = np.random.uniform(-0.01, 0.01, (num_states, num_actions))
        self._N = np.zeros((num_states, num_actions))
        self._C = np.zeros((num_states, num_actions))  # off-policy
        self.mode = mode

    def random_action(self, available_actions: list[int]) -> int:
        return random.choice(available_actions)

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
                greedy_action = np.argmax(self._Q[s])
                if a != greedy_action:
                    break
                else:
                    self._C[s, a] += W
                    self._Q[s, a] = self._Q[s, a] + (W / self._C[s, a]) * (G - self._Q[s, a])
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


if __name__ == "__main__":
    main()