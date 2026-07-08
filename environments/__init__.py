from .base import Environment
from .line_world import LineWorld
from .grid_world import GridWorld
from .rps import TwoRoundRPS
from .monty_hall_1 import MontyHall1
from .monty_hall_2 import MontyHall2

ALL_ENVS = [LineWorld, GridWorld, TwoRoundRPS, MontyHall1, MontyHall2]
