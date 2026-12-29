"""Breakout's discrete, grayscale benchmark from Beating Neural Nets with Code."""

import ale_py
import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

from .core import Start

gym.register_envs(ale_py)

FRAME_LIMIT = 108_000
BUTTONS = ("NOOP", "FIRE", "RIGHT", "LEFT")


def article_starts() -> tuple[Start, ...]:
    """The 31 Breakout NoFrameskip rows in the author's results/atari-openings.csv."""
    return tuple(Start(seed=743_519 + 43 * k, noops=k) for k in range(31))


class _BreakoutFrames(gym.Wrapper):
    """Handle opening waits and the frame budget before action repetition."""

    def __init__(self, env: gym.Env, start: Start):
        super().__init__(env)
        self.start = start
        meanings = env.unwrapped.get_action_meanings()
        self.buttons = tuple(meanings.index(name) for name in BUTTONS)
        self.action_space = gym.spaces.Discrete(len(self.buttons))

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=self.start.seed if seed is None else seed, options=options)
        opening_reward = 0.0
        for _ in range(self.start.noops):
            obs, reward, terminated, truncated, info = self.step(0)
            opening_reward += reward
            if terminated or truncated:
                raise RuntimeError("Breakout ended during the opening wait")
        return obs, {**info, "opening_reward": opening_reward}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid Breakout action: {action!r}")
        obs, reward, terminated, truncated, info = self.env.step(self.buttons[action])
        truncated = truncated or info["episode_frame_number"] >= FRAME_LIMIT
        return obs, reward, terminated, truncated, info


def make_env(start: Start) -> gym.Env:
    """Create a four-frame stack with fixed NOOPs and no automatic FIRE."""
    if start.noops < 0:
        raise ValueError("The opening wait must be nonnegative")
    env = gym.make(
        "BreakoutNoFrameskip-v4",
        frameskip=1,
        repeat_action_probability=0.0,
        full_action_space=True,
        max_num_frames_per_episode=0,
        max_episode_steps=-1,
    )
    frames = _BreakoutFrames(env, start)
    processed = AtariPreprocessing(frames, noop_max=0, frame_skip=4)
    return FrameStackObservation(processed, stack_size=4)


def reference():
    """Use EnvPool's published, already-developed policy as an optional comparator."""
    from envpool.atari.heuristic import Breakout

    player = Breakout(raw=False)
    # The policy returns a button index, not a full ALE joystick value.
    if tuple(ale_py.Action(code).name for code in player.actions) != BUTTONS:
        raise ValueError("The EnvPool controller's action ordering changed")
    return player.start()
