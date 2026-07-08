import numpy as np
import random
import environments

def main():
    env = environments.GridWorld()
    agent = MonteCarlo(env.num_states(), env.num_actions())
    epsilon = 0.1
    num_episodes = 1000

    for episode_num in range(num_episodes):
        env.reset()
        episode = []

        while not env.is_game_over():
            state = env.state_id()
            actions = env.available_actions()
            action = agent.choose_action(state, actions, epsilon=0.1)
            reward = env.step(action)
            episode.append((state, action, reward))

        returns = agent.gt(episode)
        agent.update(returns)

    print(agent._Q)

class MonteCarlo:
    def __init__(self, num_states: int, num_actions: int):
        self._score = 0
        self._Q = np.zeros((num_states, num_actions))
        self._N = np.zeros((num_states, num_actions))

    def random_action(self, available_actions: list[int]) -> int:
        return random.choice(available_actions)

    def reset(self):
        self._score = 0

    def gt(self, episode, gamma=0.99999):
        G = 0
        returns = []
        for (s, a, r) in reversed(episode):
            G = r + gamma * G
            returns.append((s, a, G))
        return returns

    def update(self,returns):
        for (s, a, G) in returns:
            self._N[s, a] += 1
            self._Q[s, a] = self._Q[s, a] + (1 / self._N[s, a]) * (G - self._Q[s, a])

    def choose_action(self, state, available_actions, epsilon):
        if random.random() < epsilon:
            return random.choice(available_actions)
        else:
            q_values = [self._Q[state, a] for a in available_actions]
            best_index = np.argmax(q_values)
            return available_actions[best_index]

if __name__ == "__main__":
    main()