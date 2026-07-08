import pygame

from environments import ALL_ENVS
from environments.base import draw_text


def draw_menu(screen, font):
    draw_text(screen, font, "Choisissez un environnement :", 120, 120)
    for i, env_cls in enumerate(ALL_ENVS):
        draw_text(screen, font, f"{i + 1} : {env_cls.NAME}", 150, 180 + i * 40)
    draw_text(screen, font, "Echap : quitter", 120, 180 + len(ALL_ENVS) * 40 + 30,
              (150, 150, 150))


def draw_env(screen, font, env, last_reward):
    draw_text(screen, font, env.NAME, 120, 40, (240, 210, 60))
    env.render(screen, font)
    y = screen.get_height() - 140
    if env.is_game_over():
        draw_text(screen, font, "PARTIE TERMINEE", 120, y, (240, 210, 60))
    else:
        actions = env.available_actions()
        legend = "   ".join(f"{i + 1}: {env.action_name(a)}"
                            for i, a in enumerate(actions))
        draw_text(screen, font, f"Actions -> {legend}", 120, y)
    reward_txt = f"{last_reward:+.1f}" if last_reward is not None else "-"
    draw_text(screen, font, f"Derniere recompense : {reward_txt}    Score : {env.score():+.1f}",
              120, y + 40)
    draw_text(screen, font, "R : recommencer    Echap : menu", 120, y + 80,
              (150, 150, 150))


def main():
    pygame.init()
    screen = pygame.display.set_mode((900, 620))
    pygame.display.set_caption("Environnements - Reinforcement Learning")
    font = pygame.font.SysFont("consolas", 22)
    clock = pygame.time.Clock()

    env = None
    last_reward = None
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if env is None:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif pygame.K_1 <= event.key <= pygame.K_9:
                        idx = event.key - pygame.K_1
                        if idx < len(ALL_ENVS):
                            env = ALL_ENVS[idx]()
                            env.reset()
                            last_reward = None
                else:
                    if event.key == pygame.K_ESCAPE:
                        env = None
                    elif event.key == pygame.K_r:
                        env.reset()
                        last_reward = None
                    elif pygame.K_1 <= event.key <= pygame.K_9:
                        actions = env.available_actions()
                        idx = event.key - pygame.K_1
                        if idx < len(actions):
                            last_reward = env.step(actions[idx])

        screen.fill((30, 30, 40))
        if env is None:
            draw_menu(screen, font)
        else:
            draw_env(screen, font, env, last_reward)
        pygame.display.flip()
        clock.tick(30)

    pygame.quit()


if __name__ == "__main__":
    main()
