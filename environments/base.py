def draw_text(screen, font, text, x, y, color=(230, 230, 230)):
    screen.blit(font.render(text, True, color), (x, y))


class Environment:

    NAME = "env"

    def num_states(self) -> int:
        raise NotImplementedError

    def num_actions(self) -> int:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError

    def state_id(self) -> int:
        raise NotImplementedError

    def available_actions(self) -> list[int]:
        raise NotImplementedError

    def step(self, action: int) -> float:
        """Joue une action et renvoie la récompense obtenue."""
        raise NotImplementedError

    def is_game_over(self) -> bool:
        raise NotImplementedError

    def score(self) -> float:
        raise NotImplementedError

    def action_name(self, action: int) -> str:
        return str(action)

    def render(self, screen, font) -> None:
        raise NotImplementedError
