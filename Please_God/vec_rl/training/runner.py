from vec_rl.training.config import Phase0Config
from vec_rl.utils.logging import get_logger
from vec_rl.registry2 import make_env, make_agent


class Runner:
    """
    Generic runner using registry + Phase0Config.

    - 对于纯 rule-based / random agent，只会调用 act()。
    - 对于像 PPO 这样的学习型 agent，如果实现了:
          store_transition(obs, action, reward, done, next_obs, info)
          on_episode_end()
      Runner 会自动调用它们。
    """

    def __init__(self, cfg: Phase0Config, logger_name: str = "train"):
        self.cfg = cfg
        self.logger = get_logger(logger_name)

        self.env = make_env(cfg.env.env_id, cfg.env)
        self.agent = make_agent(cfg.agent.agent_id, cfg.agent, self.env)

    def run(self) -> None:
        total_episodes = self.cfg.train.total_episodes
        max_steps = self.cfg.train.max_steps_per_episode
        log_interval = self.cfg.train.log_interval

        for ep in range(1, total_episodes + 1):
            obs = self.env.reset()
            ep_return = 0.0
            ep_len = 0

            done = False
            while not done and ep_len < max_steps:
                action = self.agent.act(obs)
                next_obs, reward, done, info = self.env.step(action)

                # 如果 agent 支持存储 transition，就喂给它
                if hasattr(self.agent, "store_transition"):
                    self.agent.store_transition(
                        obs=obs,
                        action=action,
                        reward=reward,
                        done=done,
                        next_obs=next_obs,
                        info=info,
                    )

                ep_return += reward
                ep_len += 1
                obs = next_obs

            # episode 结束时，如果 agent 有 on_episode_end，就调用
            if hasattr(self.agent, "on_episode_end"):
                self.agent.on_episode_end()

            if ep % log_interval == 0:
                self.logger.info(
                    f"[Episode {ep}] return={ep_return:.3f}, length={ep_len}"
                )

        self.logger.info("Run finished.")
        self.env.close()
