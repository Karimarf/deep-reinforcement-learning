import time

import matplotlib.pyplot as plt
import numpy as np

from env import line_search, grid_search, two_round_rock_paper_scissor, monty_hall
from env.model_free_env import ModelFreeEnv
from secret_envs_wrapper import SecretEnv1, SecretEnv2, SecretEnv3, SecretEnv0


class QModel:

    @staticmethod
    def choose_action_index_from_epsilon_greedy_policy(Q, state: int, epsilon: float, available_actions=None):
        if available_actions is not None and len(available_actions) == 0:
            raise ValueError("No available actions")

        if np.random.random() < epsilon:
            if available_actions is not None:
                return int(np.random.choice(available_actions))
            return int(np.random.randint(Q.shape[1]))

        if available_actions is not None:
            best_idx = np.argmax(Q[state, available_actions])
            return int(available_actions[best_idx])

        return int(np.argmax(Q[state]))

    def sarsa(self, env: ModelFreeEnv, steps_count=10_000, gamma=0.99, epsilon=0.05, alpha=0.1, available_actions=None):
        Q = np.random.random((env.maximum_states_count(), env.maximum_actions_count()))
        total_steps = 0

        while total_steps < steps_count:
            env.reset()
            s = env.current_state()
            a = self.choose_action_index_from_epsilon_greedy_policy(Q, s, epsilon, env.available_actions())

            while not env.is_game_over() and total_steps < steps_count:
                prev_score = env.score()
                env.step(a)
                total_steps += 1
                r = env.score() - prev_score
                s_prime = env.current_state()

                if env.is_game_over():
                    Q[s, a] = (1.0 - alpha) * Q[s, a] + alpha * r
                    Q[s, :] = 0.0
                    break

                next_available_actions = env.available_actions()
                a_prime = self.choose_action_index_from_epsilon_greedy_policy(
                    Q, s_prime, epsilon, next_available_actions
                )

                Q[s, a] = (1.0 - alpha) * Q[s, a] + alpha * (r + gamma * Q[s_prime, a_prime])
                s, a = s_prime, a_prime

        return Q

    def q_learning(
            self,
            env: ModelFreeEnv,
            steps_count: int = 10_000,
            gamma: float = 0.99,
            epsilon: float = 0.05,
            alpha: float = 0.1,
    ) -> np.ndarray:

        Q = np.random.random((env.maximum_states_count(), env.maximum_actions_count()))
        total_steps = 0

        while total_steps < steps_count:
            env.reset()
            s = env.current_state()

            while not env.is_game_over() and total_steps < steps_count:
                available = env.available_actions()

                a = self.choose_action_index_from_epsilon_greedy_policy(Q, s, epsilon, available)

                prev_score = env.score()
                env.step(a)
                total_steps += 1
                r = env.score() - prev_score
                s_prime = env.current_state()

                if env.is_game_over():
                    best_next_q = 0.0
                else:
                    best_next_q = np.max(Q[s_prime])

                Q[s, a] = (1.0 - alpha) * Q[s, a] + alpha * (r + gamma * best_next_q)

                s = s_prime

            if env.is_game_over():
                Q[s, :] = 0.0

        return Q

    def dyna_q(
            self,
            env: ModelFreeEnv,
            steps_count: int = 10_000,
            n_planning_steps: int = 5,
            gamma: float = 0.99,
            epsilon: float = 0.05,
            alpha: float = 0.1,
    ) -> np.ndarray:

        Q = np.random.random((env.maximum_states_count(), env.maximum_actions_count()))

        model = {}
        visited_states = []
        taken_actions = {}

        total_steps = 0

        while total_steps < steps_count:
            env.reset()
            s = env.current_state()

            while not env.is_game_over() and total_steps < steps_count:
                available = env.available_actions()
                a = self.choose_action_index_from_epsilon_greedy_policy(Q, s, epsilon, available)

                prev_score = env.score()
                env.step(a)
                total_steps += 1
                r = env.score() - prev_score
                s_prime = env.current_state()
                is_done = env.is_game_over()

                best_next_q = 0.0 if is_done else np.max(Q[s_prime])
                Q[s, a] = (1.0 - alpha) * Q[s, a] + alpha * (r + gamma * best_next_q - Q[s, a])

                if s not in taken_actions:
                    visited_states.append(s)
                    taken_actions[s] = []
                if a not in taken_actions[s]:
                    taken_actions[s].append(a)

                model[(s, a)] = (r, s_prime, is_done)

                for _ in range(n_planning_steps):
                    p_s = visited_states[np.random.randint(len(visited_states))]
                    p_a = taken_actions[p_s][np.random.randint(len(taken_actions[p_s]))]

                    p_r, p_s_prime, p_is_done = model[(p_s, p_a)]

                    p_best_next_q = 0.0 if p_is_done else np.max(Q[p_s_prime])
                    Q[p_s, p_a] = (1.0 - alpha) * Q[p_s, p_a] + alpha * (p_r + gamma * p_best_next_q - Q[p_s, p_a])

                s = s_prime

            if env.is_game_over():
                Q[s, :] = 0.0

        return Q


def test():
    all_time_sarsa = []
    all_time_qlearning = []
    all_time_dina_q = []
    line_world = line_search.LineWorldEnv(7)
    grid_world = grid_search.GridWorldEnv()
    rps = two_round_rock_paper_scissor.TwoRockPaperScissorEnv()
    monty_hall_1 = monty_hall.MontyHallEnv(3)
    monty_hall_2 = monty_hall.MontyHallEnv(5)
    q_model = QModel()
    print("line world")
    start_time = time.time()
    Q_result = q_model.sarsa(line_world, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1,
                             available_actions=line_world.available_actions())
    end_time = time.time()
    print(Q_result)
    print(f"line world in :{end_time - start_time}")
    all_time_sarsa.append(time.time() - start_time)
    start_time = time.time()
    Q_result = q_model.q_learning(line_world, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"line world in :{end_time - start_time}")
    all_time_qlearning.append(time.time() - start_time)
    start_time = time.time()
    Q_result = q_model.dyna_q(line_world, steps_count=10000, n_planning_steps=5, gamma=0.99, epsilon=0.1, alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"line world in :{end_time - start_time}")
    all_time_dina_q.append(time.time() - start_time)

    print("grid world")
    start_time = time.time()
    Q_result = q_model.sarsa(grid_world, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1,
                             available_actions=grid_world.available_actions())
    end_time = time.time()
    print(Q_result)
    print(f"grid world in :{end_time - start_time}")
    all_time_sarsa.append(time.time() - start_time)
    start_time = time.time()
    Q_result = QModel.q_learning(q_model, grid_world, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"grid world in :{end_time - start_time}")
    all_time_qlearning.append(time.time() - start_time)
    start_time = time.time()
    Q_result = QModel.dyna_q(q_model, grid_world, steps_count=10000, n_planning_steps=5, gamma=0.99, epsilon=0.1,
                             alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"grid world in :{end_time - start_time}")
    all_time_dina_q.append(time.time() - start_time)

    print("rps")
    start_time = time.time()
    Q_result = q_model.sarsa(rps, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1,
                             available_actions=rps.available_actions())
    end_time = time.time()
    print(Q_result)
    print(f"rps in :{end_time - start_time}")
    all_time_sarsa.append(time.time() - start_time)
    start_time = time.time()
    Q_result = QModel.q_learning(q_model, rps, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"rps in :{end_time - start_time}")
    all_time_qlearning.append(time.time() - start_time)
    start_time = time.time()
    Q_result = QModel.dyna_q(q_model, rps, steps_count=10000, n_planning_steps=5, gamma=0.99, epsilon=0.1, alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"rps in :{end_time - start_time}")
    all_time_dina_q.append(time.time() - start_time)

    print("monty hall 1")
    start_time = time.time()
    Q_result = q_model.sarsa(monty_hall_1, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1,
                             available_actions=monty_hall_1.available_actions())
    end_time = time.time()
    print(Q_result)
    print(f"monty hall 1 in :{end_time - start_time}")
    all_time_sarsa.append(time.time() - start_time)
    start_time = time.time()
    Q_result = QModel.q_learning(q_model, monty_hall_1, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"monty hall 1 in :{end_time - start_time}")
    all_time_qlearning.append(time.time() - start_time)
    start_time = time.time()
    Q_result = QModel.dyna_q(q_model, monty_hall_1, steps_count=10000, n_planning_steps=5, gamma=0.99, epsilon=0.1,
                             alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"monty hall 1 in :{end_time - start_time}")
    all_time_dina_q.append(time.time() - start_time)

    print("monty hall 2")
    start_time = time.time()
    Q_result = q_model.sarsa(monty_hall_2, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1,
                             available_actions=monty_hall_2.available_actions())
    end_time = time.time()
    print(Q_result)
    print(f"monty hall 2 in :{end_time - start_time}")
    all_time_sarsa.append(time.time() - start_time)
    start_time = time.time()
    Q_result = QModel.q_learning(q_model, monty_hall_2, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"monty hall 2 in :{end_time - start_time}")
    all_time_qlearning.append(time.time() - start_time)
    start_time = time.time()
    Q_result = QModel.dyna_q(q_model, monty_hall_2, steps_count=10000, n_planning_steps=5, gamma=0.99, epsilon=0.1,
                             alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"monty hall 2 in :{end_time - start_time}")
    all_time_dina_q.append(time.time() - start_time)

    secret_env_0 = SecretEnv0()
    secret_env_1 = SecretEnv1()
    secret_env_2 = SecretEnv2()
    secret_env_3 = SecretEnv3()

    print("secret_env_0")
    start_time = time.time()
    Q_result = q_model.sarsa(secret_env_0, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1,
                             available_actions=secret_env_0.available_actions())
    end_time = time.time()
    print(Q_result)
    print(f"secret_env_0 in :{end_time - start_time}")
    all_time_sarsa.append(time.time() - start_time)
    start_time = time.time()
    Q_result = q_model.q_learning(secret_env_0, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"secret_env_0 in :{end_time - start_time}")
    all_time_qlearning.append(time.time() - start_time)
    start_time = time.time()
    Q_result = q_model.dyna_q(secret_env_0, steps_count=10000, n_planning_steps=5, gamma=0.99, epsilon=0.1, alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"secret_env_0 in :{end_time - start_time}")
    all_time_dina_q.append(time.time() - start_time)

    print("secret_env_1")
    start_time = time.time()
    Q_result = q_model.sarsa(secret_env_1, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1,
                             available_actions=secret_env_1.available_actions())
    end_time = time.time()
    print(Q_result)
    print(f"secret_env_1 in :{end_time - start_time}")
    all_time_sarsa.append(time.time() - start_time)
    start_time = time.time()
    Q_result = q_model.q_learning(secret_env_1, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"secret_env_1 in :{end_time - start_time}")
    all_time_qlearning.append(time.time() - start_time)
    start_time = time.time()
    Q_result = q_model.dyna_q(secret_env_1, steps_count=10000, n_planning_steps=5, gamma=0.99, epsilon=0.1, alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"secret_env_1 in :{end_time - start_time}")
    all_time_dina_q.append(time.time() - start_time)

    print("secret_env_2")
    start_time = time.time()
    Q_result = q_model.sarsa(secret_env_2, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1,
                             available_actions=secret_env_2.available_actions())
    end_time = time.time()
    print(Q_result)
    print(f"secret_env_2 in :{end_time - start_time}")
    all_time_sarsa.append(time.time() - start_time)
    start_time = time.time()
    Q_result = q_model.q_learning(secret_env_2, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"secret_env_2 in :{end_time - start_time}")
    all_time_qlearning.append(time.time() - start_time)
    start_time = time.time()
    Q_result = q_model.dyna_q(secret_env_2, steps_count=10000, n_planning_steps=5, gamma=0.99, epsilon=0.1, alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"secret_env_2 in :{end_time - start_time}")
    all_time_dina_q.append(time.time() - start_time)

    print("secret_env_3")
    start_time = time.time()
    Q_result = q_model.sarsa(secret_env_3, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1,
                             available_actions=secret_env_3.available_actions())
    end_time = time.time()
    print(Q_result)
    print(f"secret_env_3 in :{end_time - start_time}")
    all_time_sarsa.append(time.time() - start_time)
    start_time = time.time()
    Q_result = q_model.q_learning(secret_env_3, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"secret_env_3 in :{end_time - start_time}")
    all_time_qlearning.append(time.time() - start_time)
    start_time = time.time()
    Q_result = q_model.dyna_q(secret_env_3, steps_count=10000, n_planning_steps=5, gamma=0.99, epsilon=0.1, alpha=0.1)
    end_time = time.time()
    print(Q_result)
    print(f"secret_env_3 in :{end_time - start_time}")
    all_time_dina_q.append(time.time() - start_time)

    plt.figure()
    plt.plot(all_time_sarsa)
    plt.plot(all_time_qlearning)
    plt.plot(all_time_dina_q)
    plt.xlabel("Env")
    plt.ylabel("Temps")
    plt.xticks(ticks=range(len(all_time_sarsa)),
               labels=["Line World", "Grid World", "RPS", "Monty Hall 3", "Monty Hall 5", "Secret Env 0",
                       "Secret Env 1", "Secret Env 2", "Secret Env 3"])
    plt.legend(["SARSA", "Q-Learning", "Dina-Q"])
    plt.show()


if __name__ == "__main__":
    test()
