from pathlib import Path
import time
import pybullet as p

from stable_baselines3 import PPO
from f1_circuit_env import F1CircuitEnv


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "prototype"
    / "ppo_rf1_prototype.zip"
)


def main():

    # Check that the trained model exists
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    # Initialise the visible racing environment
    env = F1CircuitEnv(render=True)

    try:

        # Load the trained PPO agent
        model = PPO.load(
            str(MODEL_PATH),
            device="cpu"
        )

        print("Trained PPO model loaded successfully!")

        obs, info = env.reset()

        episode = 1
        total_reward = 0.0

        print("\nStarting autonomous driving...")
        print("Press Ctrl+C to exit.")

        while p.isConnected(env.client):

            # Allow PPO to select the vehicle controls
            action, _ = model.predict(
                obs,
                deterministic=True
            )

            # Execute the selected action
            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += reward

            # Follow the vehicle with the debug camera
            position, _ = p.getBasePositionAndOrientation(
                env.car_id,
                physicsClientId=env.client
            )

            p.resetDebugVisualizerCamera(
                cameraDistance=4.0,
                cameraYaw=40,
                cameraPitch=-45,
                cameraTargetPosition=position,
                physicsClientId=env.client
            )

            # Report the results when an episode ends
            if terminated or truncated:

                print(f"\nEpisode {episode} completed")
                print(f"Total reward: {total_reward:.2f}")
                print(f"Progress: {info['lap_progress']:.2f} m")
                print(f"Duration: {info['episode_time']:.2f}s")
                print(f"Collision: {info['hit_wall']}")
                print(f"Off-track: {info['off_track']}")
                print(f"Lap completed: {info['lap_completed']}")
                print(f"Time limit reached: {truncated}")

                if info["lap_completed"]:
                    print(f"Lap time: {info['fastest_lap']:.2f}s")

                time.sleep(1.0)

                if not p.isConnected(env.client):
                    break

                obs, info = env.reset()

                episode += 1
                total_reward = 0.0

            # Slow playback towards real-time speed
            time.sleep(env.dt)

    except KeyboardInterrupt:
        print("\nStopping autonomous driving...")

    except p.error:
        if p.isConnected(env.client):
            raise
        print("\nSimulation window disconnected.")

    finally:
        env.close()


if __name__ == "__main__":
    main()