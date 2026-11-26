import json
from pathlib import Path

import numpy as np
import gymnasium as gym
from gymnasium import spaces

class F1CircuitEnv(gym.Env):

    def __init__(self, track_dir="circuits/prototype_gp"):
        super().__init__()

        self.track_dir = Path(track_dir)

        # Load circuit metadata
        with open(self.track_dir / "track.json", "r") as file:
            self.track_data = json.load(file)

        # Load centreline coordinates
        self.centerline = np.genfromtxt(
            self.track_dir / "centerline.csv",
            delimiter=",",
            names=True
        )

        # Load track boundaries
        self.boundaries = np.genfromtxt(
            self.track_dir / "boundaries.csv",
            delimiter=",",
            names=True
        )

        # Load checkpoints
        self.checkpoints = np.genfromtxt(
            self.track_dir / "checkpoints.csv",
            delimiter=",",
            names=True
        )

        # Circuit properties
        self.track_length = float(self.track_data["actual_length_m"])
        self.track_width = float(self.track_data["track_width_m"])

        # Convert structured CSV data into an (N, 2) coordinate array
        self.track_points = np.column_stack((
            self.centerline["x_m"],
            self.centerline["y_m"]
        ))

        # Connect the last point back to the first
        self.segment_starts = self.track_points
        self.segment_ends = np.roll(self.track_points, -1, axis=0)

        # Calculate vectors and lengths for every segment
        self.segment_vectors = self.segment_ends - self.segment_starts

        self.segment_lengths = np.linalg.norm(
            self.segment_vectors, axis=1
        )

        # Calculate cumulative distance along the circuit
        self.cumulative_lengths = np.concatenate((
            [0.0],
            np.cumsum(self.segment_lengths)
        ))

        # Total centreline length
        self.track_perimeter = float(self.cumulative_lengths[-1])

        print("Circuit loaded successfully!")
        print(f"Track length: {self.track_length:.2f} metres")
        print(f"Track width: {self.track_width:.2f} metres")
        print(f"Centreline points: {len(self.centerline)}")
        print(f"Checkpoints: {len(self.checkpoints)}")


    def _closest_s_and_dist(self, x, y):

        # Current vehicle position
        point = np.array([x, y], dtype=float)

        # Vector from each segment start to the vehicle
        relative = point - self.segment_starts

        # Project the vehicle onto each centreline segment
        squared_lengths = np.maximum(
            self.segment_lengths ** 2,
            1e-12
        )

        t = np.sum(
            relative * self.segment_vectors,
            axis=1
        ) / squared_lengths

        # Keep projections within each segment
        t = np.clip(t, 0.0, 1.0)

        # Closest candidate point on every segment
        projections = (
            self.segment_starts
            + t[:, None] * self.segment_vectors
        )

        # Distance from vehicle to each candidate
        distances_squared = np.sum(
            (projections - point) ** 2,
            axis=1
        )

        # Find nearest segment
        index = int(np.argmin(distances_squared))

        # Progress along the closed centreline
        s = (
            self.cumulative_lengths[index]
            + t[index] * self.segment_lengths[index]
        )

        s %= self.track_perimeter

        # Distance from centreline
        dist = float(np.sqrt(distances_squared[index]))

        return float(s), dist


if __name__ == "__main__":
    
    env = F1CircuitEnv()

    # Test using the first centerline point
    x, y = env.track_points[0]

    s, dist = env._closest_s_and_dist(x, y)

    print("\nGeometry test:")
    print(f"Progress: {s:.2f} metres")
    print(f"Distance from centreline: {dist:.4f} metres")
    print(f"Calculated perimeter: {env.track_perimeter:.2f} metres")