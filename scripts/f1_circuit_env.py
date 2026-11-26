import json
from pathlib import Path
import math
import pybullet as p
import pybullet_data
import numpy as np
import time
import gymnasium as gym
from gymnasium import spaces

class F1CircuitEnv(gym.Env):

    def __init__(self, track_dir="circuits/prototype_gp", scale_factor=0.1, render = False):

        super().__init__()

        self.render = render

        # PyBullet simulation state
        self.client = None
        self.car_id = None

        # track wall properties (simulation meters)
        self.WALL_HEIGHT = 0.25
        self.WALL_THICKNESS = 0.06
        self.WALL_STRIDE = 5

        self.scale_factor = float(scale_factor)

        if not np.isfinite(self.scale_factor) or self.scale_factor <= 0:
            raise ValueError("Scale factor must be positive and finite.")

        # locat the project root independently of the working directory
        self.project_root = Path(__file__).resolve().parent.parent

        # resolve the circuit directory relative to the project root
        self.track_dir = self.project_root / track_dir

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
        self.original_track_length = float(
            self.track_data["actual_length_m"]
        )

        self.original_track_width = float(
            self.track_data["track_width_m"]
        )

        # scaled circuit properties
        self.track_length = (
            self.original_track_length * self.scale_factor
        )

        self.track_width = (
            self.original_track_width * self.scale_factor
        )

        self.HALF_W = self.track_width / 2.0

        # Scaled centerline coordinates
        self.track_points = np.column_stack((
            self.centerline["x_m"],
            self.centerline["y_m"]
        )) * self.scale_factor

        # scaled left boundary coordinates
        self.left_boundary = np.column_stack((
            self.boundaries["left_x_m"],
            self.boundaries["left_y_m"]
        )) * self.scale_factor

        # scaled right boundary coordinates
        self.right_boundary = np.column_stack((
            self.boundaries["right_x_m"],
            self.boundaries["right_y_m"]
        )) * self.scale_factor

        # scaled checkpoint coordinates
        self.checkpoint_points = np.column_stack((
            self.checkpoints["x_m"],
            self.checkpoints["y_m"]
        )) * self.scale_factor

        # scaled checkpoint distances
        self.checkpoint_distances = (
            self.checkpoints["distance_m"] * self.scale_factor
        )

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
        print(f"Scale factor: {self.scale_factor}")
        print(f"Original length: {self.original_track_length:.2f} m")
        print(f"Simulated length: {self.track_length:.2f} m")
        print(f"Original width: {self.original_track_width:.2f} m")
        print(f"Simulated width: {self.track_width:.2f} m")
        print(f"Centreline points: {len(self.track_points)}")
        print(f"Checkpoints: {len(self.checkpoint_points)}")

    def _make_wall_segment(self, start, end):
        # calculate the vector between the two boundary points
        dx = float(end[0] - start[0])
        dy = float(end[1] - start[1])

        # calculate the length of the wall segment
        length = math.hypot(dx, dy)

        # ignore duplicate or invalide segments
        if length < 1e-6:
            return

        # Calculate the midpoint of the wall
        midpoint = [
            float((start[0] + end[0]) / 2),
            float((start[1] + end[1]) / 2),
            self.WALL_HEIGHT / 2
        ]

        # Calculate the orientation of the wall
        yaw = math.atan2(dy, dx)

        orientation = p.getQuaternionFromEuler(
            [0, 0, yaw]
        )

        # Dimensions of the wall
        half_extents = [
            (length + self.WALL_THICKNESS) / 2,
            self.WALL_THICKNESS / 2,
            self.WALL_HEIGHT / 2
        ]

        # Create the physical collision shape
        collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            physicsClientId=self.client
        )

        # Create the visible wall
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=[0.85, 0.85, 0.85, 1.0],
            physicsClientId=self.client
        )

        # Add the wall to the simulation
        return p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=midpoint,
            baseOrientation=orientation,
            physicsClientId=self.client
        )

    def _build_ground(self):
        # Combine both track boundaries
        points = np.vstack((
            self.left_boundary,
            self.right_boundary
        ))

        # Calculate the circuit's bounding box
        min_xy = np.min(points, axis=0)
        max_xy = np.max(points, axis=0)

        # Additional space around the circuit
        margin = 10.0

        # Calculate the ground dimensions
        centre = (min_xy + max_xy) / 2
        half_size = (max_xy - min_xy) / 2 + margin

        half_extents = [
            float(half_size[0]),
            float(half_size[1]),
            0.1
        ]

        # Create the physical ground
        collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            physicsClientId=self.client
        )

        # Create the visible ground
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=[0.35, 0.45, 0.35, 1.0],
            physicsClientId=self.client
        )

        # Position the ground beneath the circuit
        self.ground_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=[
                float(centre[0]),
                float(centre[1]),
                -0.1
            ],
            physicsClientId=self.client
        )

    def _build_road_surface(self):
                print("Building road surface...")
    
                vertices = []
                indices = []
    
                # Number of boundary coordinate pairs
                n = len(self.left_boundary)
    
                # Generate vertices using both boundaries
                for i in range(n):
                    left = self.left_boundary[i]
                    right = self.right_boundary[i]
    
                    vertices.append([
                        float(left[0]),
                        float(left[1]),
                        0.005
                    ])
    
                    vertices.append([
                        float(right[0]),
                        float(right[1]),
                        0.005
                    ])
    
                # Connect consecutive vertices into triangles
                for i in range(n):
                    next_i = (i + 1) % n
    
                    left_current = 2 * i
                    right_current = 2 * i + 1
    
                    left_next = 2 * next_i
                    right_next = 2 * next_i + 1
    
                    indices.extend([
                        left_current,
                        right_current,
                        left_next,
    
                        right_current,
                        right_next,
                        left_next
                    ])
    
                # Create the visual road mesh
                visual = p.createVisualShape(
                    shapeType=p.GEOM_MESH,
                    vertices=vertices,
                    indices=indices,
                    rgbaColor=[0.18, 0.18, 0.18, 1.0],
                    physicsClientId=self.client
                )
    
                # Add the road surface to the simulation
                self.road_id = p.createMultiBody(
                    baseMass=0,
                    baseCollisionShapeIndex=-1,
                    baseVisualShapeIndex=visual,
                    basePosition=[0, 0, 0],
                    physicsClientId=self.client
                )
    
                print("Road surface built successfully!")

    def _build_circuit(self):
        print("Building circuit boundaries...")

        start_time = time.perf_counter()
        wall_count = 0

        # Temporarily disable GUI rendering during construction
        if self.render:
            p.configureDebugVisualizer(
                p.COV_ENABLE_RENDERING,
                0,
                physicsClientId=self.client
            )

        try:
            for boundary in (
                self.left_boundary,
                self.right_boundary
            ):
                # Reduce physical wall resolution
                points = boundary[::self.WALL_STRIDE]

                for i in range(len(points)):
                    start = points[i]
                    end = points[(i + 1) % len(points)]

                    wall_id = self._make_wall_segment(
                        start, end
                    )

                    if wall_id is not None:
                        wall_count += 1

                    # Display construction progress
                    if wall_count % 100 == 0:
                        print(
                            f"Built {wall_count} wall segments",
                            flush=True
                        )

        finally:
            if self.render:
                p.configureDebugVisualizer(
                    p.COV_ENABLE_RENDERING,
                    1,
                    physicsClientId=self.client
                )

        elapsed = time.perf_counter() - start_time

        print(f"Circuit built with {wall_count} wall segments")
        print(f"Build time: {elapsed:.2f} seconds")

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Connect to PyBullet
        if self.client is None:
            self.client = p.connect(
                p.GUI if self.render else p.DIRECT
            )

        # Reset the simulation
        p.resetSimulation(
            physicsClientId=self.client
        )

        # Configure PyBullet
        p.setAdditionalSearchPath(
            pybullet_data.getDataPath(),
            physicsClientId=self.client
        )

        p.setGravity(
            0, 0, -9.81,
            physicsClientId=self.client
        )

        p.setRealTimeSimulation(
            0,
            physicsClientId=self.client
        )

        p.setTimeStep(
            1.0 / 60.0,
            physicsClientId=self.client
        )

        # Create the ground plane
        self._build_ground()

        # generate the asphalt road surface
        self._build_road_surface()

        # Generate the circuit
        self._build_circuit()

        # Configure the overview camera
        if self.render:
            centre = np.mean(self.track_points, axis=0)

            extent = float(
                np.max(np.ptp(self.track_points, axis=0))
            )

            p.resetDebugVisualizerCamera(
                cameraDistance=extent * 1.5,
                cameraYaw=0,
                cameraPitch=-89,
                cameraTargetPosition=[
                    float(centre[0]),
                    float(centre[1]),
                    0
                ],
                physicsClientId=self.client
            )

        print("Simulation initialised successfully!")

        return None, {}


    def close(self):
        if self.client is not None:
            if p.isConnected(self.client):
                p.disconnect(self.client)

            self.client = None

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
    
    env = F1CircuitEnv(render=True)

    try:
        env.reset()

        print("\nCircuit rendering test")
        print("Press Ctrl+C to close the simulation.")

        while p.isConnected(env.client):
            p.stepSimulation(
                physicsClientId=env.client
            )

            time.sleep(1.0 / 60.0)

    except KeyboardInterrupt:
        print("\nClosing simulation...")

    finally:
        env.close()