from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from f1_circuit_env import F1CircuitEnv


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models" / "prototype"
LOG_DIR = PROJECT_ROOT / "logs" / "prototype"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

TOTAL_TIMESTEPS = 10_240
SEED = 42


def main():

    # Initialise the racing environment
    env = F1CircuitEnv(render=False)

    # Record episode statistics
    env = Monitor(
        env,
        filename=str(LOG_DIR / "rf1_monitor.csv")
    )

    try:

        # Initialise a fresh PPO agent
        model = PPO(
            policy="CnnPolicy",
            env=env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            gamma=0.99,
            verbose=1,
            seed=SEED,
            device="cpu"
        )

        print("\nStarting preliminary PPO training...")

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS
        )

        # Save the trained model
        model_path = MODEL_DIR / "ppo_rf1_prototype"

        model.save(str(model_path))

        print("\nTraining completed successfully!")
        print(f"Model saved to: {model_path}.zip")

    finally:
        env.close()


if __name__ == "__main__":
    main()