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
        self.wall_ids = set()
        self.world_built = False

        # track wall properties (simulation meters)
        self.WALL_HEIGHT = 0.25
        self.WALL_THICKNESS = 0.06
        self.WALL_STRIDE = 10

        # centerline properties
        self.LINE_WIDTH = 0.04
        self.LINE_LENGTH = 0.4
        self.LINE_INTERVAL = 1.0

        # vehicle dynamics properties
        self.V_MAX = 6.0
        self.W_MAX = 2.8
        self.dt = 1.0 / 60.0

        # continuous action space: throttle and steering
        self.action_space = spaces.Box(
            low = -1.0,
            high = 1.0,
            shape = (2, ),
            dtype = np.float32
        )

        self.obs_w = 84
        self.obs_h = 84

        # greyscale observation space: front-facing camera
        self.observation_space = spaces.Box(
            low = 0,
            high = 255,
            shape = (self.obs_h, self.obs_w, 1),
            dtype = np.uint8
        )

        self.scale_factor = float(scale_factor)

        if not np.isfinite(self.scale_factor) or self.scale_factor <= 0:
            raise ValueError("Scale factor must be positive and finite.")

        # locate the project root independently of the working directory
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

        # Maximum episode duration based on circuit length
        self.SLOW_SPEED_FRAC = 0.25
        self.EPISODE_SLACK = 3.0

        slow_speed = self.V_MAX * self.SLOW_SPEED_FRAC

        distance_per_step = slow_speed * self.dt

        self.max_steps = int(math.ceil(
            (self.track_perimeter / distance_per_step)
            * self.EPISODE_SLACK
        ))

        # Maximum episode duration based on circuit length
        self.SLOW_SPEED_FRAC = 0.25
        self.EPISODE_SLACK = 3.0

        slow_speed = self.V_MAX * self.SLOW_SPEED_FRAC

        distance_per_step = slow_speed * self.dt

        self.max_steps = int(math.ceil(
            (self.track_perimeter / distance_per_step)
            * self.EPISODE_SLACK
        ))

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


    def _build_centreline(self):
        print("Building centreline markings...")

        vertices = []
        indices = []

        # Distance between centreline coordinates
        spacing = self.track_length / len(self.track_points)

        # Determine the interval between markings
        stride = max(1, round(self.LINE_INTERVAL / spacing))

        for i in range(0, len(self.track_points), stride):

            start = self.track_points[i]
            end = self.track_points[
                (i + 1) % len(self.track_points)
            ]

            direction = end - start
            length = np.linalg.norm(direction)

            if length < 1e-6:
                continue

            direction = direction / length

            # Perpendicular direction
            normal = np.array([
                -direction[1],
                direction[0]
            ])

            half_width = self.LINE_WIDTH / 2
            half_length = self.LINE_LENGTH / 2

            # Calculate the four corners of the marking
            corners = [
                start - direction * half_length - normal * half_width,
                start + direction * half_length - normal * half_width,
                start + direction * half_length + normal * half_width,
                start - direction * half_length + normal * half_width
            ]

            offset = len(vertices)

            for corner in corners:
                vertices.append([
                    float(corner[0]),
                    float(corner[1]),
                    0.01
                ])

            indices.extend([
                offset, offset + 1, offset + 2,
                offset, offset + 2, offset + 3
            ])

        # Create a single visual mesh
        visual = p.createVisualShape(
            shapeType=p.GEOM_MESH,
            vertices=vertices,
            indices=indices,
            rgbaColor=[1.0, 1.0, 1.0, 1.0],
            physicsClientId=self.client
        )

        self.centreline_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=visual,
            basePosition=[0, 0, 0],
            physicsClientId=self.client
        )

        print("Centreline markings built successfully!")

    def _build_circuit(self):
        print("Building circuit boundaries...")

        start_time = time.perf_counter()
        wall_count = 0

        self.wall_ids.clear()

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
                        self.wall_ids.add(wall_id)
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

    def _get_spawn_pose(self):
        # Get the first two centreline coordinates
        start = self.track_points[0]
        next_point = self.track_points[1]

        # Calculate the forward direction
        direction = next_point - start

        # Calculate the vehicle heading in radians
        yaw = math.atan2(
            float(direction[1]),
            float(direction[0])
        )

        # Vehicle starting position
        position = [
            float(start[0]),
            float(start[1]),
            0.1
        ]

        # Convert heading into a PyBullet quaternion
        orientation = p.getQuaternionFromEuler(
            [0, 0, yaw]
        )

        return position, orientation

    def _spawn_car(self):
        # Calculate starting position and orientation
        position, orientation = self._get_spawn_pose()

        # Vehicle dimensions
        half_extents = [0.20, 0.10, 0.05]

        # Create the physical vehicle
        collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            physicsClientId=self.client
        )

        # Create the visible vehicle
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=[0.2, 0.6, 1.0, 1.0],
            physicsClientId=self.client
        )

        # Spawn the vehicle
        self.car_id = p.createMultiBody(
            baseMass=2.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=position,
            baseOrientation=orientation,
            physicsClientId=self.client
        )

        # Configure vehicle friction
        p.changeDynamics(
            self.car_id,
            -1,
            lateralFriction=1.2,
            rollingFriction=0.02,
            restitution=0.0,
            physicsClientId=self.client
        )

        # Initialise vehicle state
        self.v = 0.0
        self.w = 0.0
        self.steps = 0

        # Initialise progress tracking
        self.last_pos = (position[0], position[1])

        self.last_s, _ = self._closest_s_and_dist(
            position[0], position[1]
        )

        print("Vehicle spawned successfully!")
        print(f"Starting position: {position}")
        print(f"Starting progress: {self.last_s:.2f} m")

    def _reset_car(self):
        # Retrieve the original starting pose
        position, orientation = self._get_spawn_pose()

        # Reposition the existing vehicle
        p.resetBasePositionAndOrientation(
            self.car_id,
            position,
            orientation,
            physicsClientId=self.client
        )

        # Remove remaining vehicle velocity
        p.resetBaseVelocity(
            self.car_id,
            linearVelocity=[0.0, 0.0, 0.0],
            angularVelocity=[0.0, 0.0, 0.0],
            physicsClientId=self.client
        )

        # Reset vehicle state
        self.v = 0.0
        self.w = 0.0
        self.steps = 0

        # Reset progress tracking
        self.last_pos = (position[0], position[1])

        self.last_s, _ = self._closest_s_and_dist(
            position[0], position[1]
        )

    def _apply_action(self, action):
        # Extract throttle and steering inputs
        throttle = float(np.clip(action[0], -1.0, 1.0))
        steer = float(np.clip(action[1], -1.0, 1.0))

        # Minimum forward speed
        v_min = 0.25 * self.V_MAX

        # Calculate target forward speed
        target_v = v_min + (
            (throttle + 1.0) / 2.0
        ) * (self.V_MAX - v_min)

        # Calculate target angular velocity
        target_w = steer * self.W_MAX

        # Reduce speed during sharp turns
        target_v *= (1.0 - 0.6 * abs(steer))

        # Smooth acceleration and steering
        self.v += (target_v - self.v) * 0.40
        self.w += (target_w - self.w) * 0.60

        # Get the vehicle's current orientation
        _, orientation = p.getBasePositionAndOrientation(
            self.car_id,
            physicsClientId=self.client
        )

        yaw = p.getEulerFromQuaternion(orientation)[2]

        # Convert forward speed into world coordinates
        vx = self.v * math.cos(yaw)
        vy = self.v * math.sin(yaw)

        # Apply vehicle movement
        p.resetBaseVelocity(
            self.car_id,
            linearVelocity=[vx, vy, 0.0],
            angularVelocity=[0.0, 0.0, self.w],
            physicsClientId=self.client
        )

        # Advance the physics simulation
        p.stepSimulation(
            physicsClientId=self.client
        )

    def _get_obs(self):
        # Get the vehicle's current position and orientation
        position, orientation = p.getBasePositionAndOrientation(
            self.car_id,
            physicsClientId=self.client
        )

        # Calculate the vehicle's forward direction
        rotation = p.getMatrixFromQuaternion(orientation)

        forward = np.array([
            rotation[0],
            rotation[3],
            rotation[6]
        ])

        # Position the camera above the vehicle
        camera_position = np.array(position) + np.array([
            0.0, 0.0, 0.20
        ])

        # Point the camera forwards
        camera_target = camera_position + 1.8 * forward

        # Calculate the camera view matrix
        view = p.computeViewMatrix(
            camera_position.tolist(),
            camera_target.tolist(),
            [0, 0, 1]
        )

        # Calculate the camera projection matrix
        projection = p.computeProjectionMatrixFOV(
            fov=110,
            aspect=self.obs_w / self.obs_h,
            nearVal=0.01,
            farVal=20.0
        )

        # Capture the camera image
        _, _, rgba, _, _ = p.getCameraImage(
            width=self.obs_w,
            height=self.obs_h,
            viewMatrix=view,
            projectionMatrix=projection,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.client
        )

        # Convert the image into a NumPy array
        rgba = np.array(
            rgba,
            dtype=np.uint8
        ).reshape((self.obs_h, self.obs_w, 4))

        # Convert RGB into grayscale
        gray = (
            0.299 * rgba[:, :, 0]
            + 0.587 * rgba[:, :, 1]
            + 0.114 * rgba[:, :, 2]
        ).astype(np.uint8)

        # Return the observation with a channel dimension
        return gray[:, :, None]

    def _check_collision(self):
        # Retrieve all contacts involving the vehicle
        contacts = p.getContactPoints(
            bodyA=self.car_id,
            physicsClientId=self.client
        )

        for contact in contacts:

            other_body = contact[2]
            normal_force = contact[9]

            # Check whether the contact involves a track wall
            if other_body in self.wall_ids:

                # Ignore insignificant numerical contacts
                if normal_force > 1.0:
                    return True

        return False

    def _check_off_track(self):
        # Retrieve the vehicle's current position
        position, _ = p.getBasePositionAndOrientation(
            self.car_id,
            physicsClientId=self.client
        )

        # Calculate distance from the centreline
        _, dist = self._closest_s_and_dist(
            position[0],
            position[1]
        )

        # Determine whether the vehicle has left the track
        off_track = dist > (self.HALF_W * 0.95)

        return bool(off_track)

    def _reset_lap_tracking(self):
        self.completed_laps = 0
        self.current_lap_steps = 0
        self.lap_times = []
        self.fastest_lap = None
        self.lap_progress = 0.0

        self.num_checkpoints = len(self.checkpoint_distances)
        self.visited_cps = set()

    def _update_lap_tracking(self, hit_wall=False, off_track=False):
        # Retrieve the vehicle's current position
        position, _ = p.getBasePositionAndOrientation(
            self.car_id,
            physicsClientId=self.client
        )

        # Calculate current track progress
        s, dist = self._closest_s_and_dist(
            position[0],
            position[1]
        )

        P = self.track_perimeter
        previous_s = self.last_s

        # Calculate signed progress
        ds = s - previous_s

        # Handle crossing the start/finish line
        if ds < -P / 2:
            ds += P
        elif ds > P / 2:
            ds -= P

        self.last_s = s
        self.current_lap_steps += 1

        # Do not award progress following a failure
        if hit_wall or off_track:
            return 0.0, dist, False

        self.lap_progress += ds

        # Identify checkpoints crossed in the forward direction
        if ds > 0:
            for i, checkpoint in enumerate(
                self.checkpoint_distances
            ):
                distance_to_cp = (
                    checkpoint - previous_s
                ) % P

                if 0 < distance_to_cp <= ds:
                    self.visited_cps.add(i)

        # Detect forward crossing of the finish line
        crossed_start = (
            previous_s > 0.75 * P
            and s < 0.25 * P
            and ds > 0
        )

        lap_completed = False

        # Validate the completed lap
        if (
            crossed_start
            and self.lap_progress >= 0.95 * P
            and len(self.visited_cps) == self.num_checkpoints
        ):
            lap_time = self.current_lap_steps * self.dt

            self.completed_laps += 1
            self.lap_times.append(lap_time)
            self.fastest_lap = min(self.lap_times)

            lap_completed = True

            print(
                f"Lap completed | "
                f"Time: {lap_time:.2f}s"
            )

            # Prepare for the next lap
            self.current_lap_steps = 0
            self.lap_progress = 0.0
            self.visited_cps.clear()

        return float(ds), float(dist), lap_completed

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Connect to PyBullet if necessary
        if self.client is None or not p.isConnected(self.client):
            self.client = p.connect(
                p.GUI if self.render else p.DIRECT
            )

            self.world_built = False

        # Only construct the circuit once
        if not self.world_built:

            p.resetSimulation(
                physicsClientId=self.client
            )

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
                self.dt,
                physicsClientId=self.client
            )

            # Construct the environment
            self._build_ground()
            self._build_road_surface()
            self._build_centreline()
            self._build_circuit()

            # Create the vehicle
            self._spawn_car()

            self.world_built = True

            print("Simulation initialised successfully!")

        else:
            # Reuse the existing circuit
            self._reset_car()

        # Refresh collision information after repositioning
        p.performCollisionDetection(
            physicsClientId=self.client
        )

        # Reset lap tracking
        self._reset_lap_tracking()

        # Configure the debug camera
        if self.render:
            position, _ = p.getBasePositionAndOrientation(
                self.car_id,
                physicsClientId=self.client
            )

            p.resetDebugVisualizerCamera(
                cameraDistance=4.0,
                cameraYaw=40,
                cameraPitch=-45,
                cameraTargetPosition=position,
                physicsClientId=self.client
            )

        # Return the initial observation
        obs = self._get_obs()

        return obs, {}

    def step(self, action):
        # Increment episode step counter
        self.steps += 1

        # Apply vehicle controls and advance physics
        self._apply_action(action)

        # Retrieve actual vehicle velocity
        linear_velocity, angular_velocity = p.getBaseVelocity(
            self.car_id,
            physicsClientId=self.client
        )

        speed = math.hypot(
            linear_velocity[0],
            linear_velocity[1]
        )

        yaw_rate = float(angular_velocity[2])

        # Check failure conditions
        hit_wall = self._check_collision()
        off_track = self._check_off_track()

        # Update progress and lap tracking
        ds, dist, lap_completed = self._update_lap_tracking(
            hit_wall,
            off_track
        )

        # Temporary progress-based reward
        reward = 3.0 * ds

        # Episode termination conditions
        terminated = bool(
            hit_wall or off_track or lap_completed
        )

        # Episode time limit
        truncated = bool(
            self.steps >= self.max_steps
            and not terminated
        )

        # Capture the next observation
        obs = self._get_obs()

        # Collect performance metrics
        info = {
            "speed": float(speed),
            "yaw_rate": yaw_rate,
            "dist": float(dist),
            "ds": float(ds),
            "hit_wall": hit_wall,
            "off_track": off_track,
            "completed_laps": self.completed_laps,
            "lap_completed": lap_completed,
            "lap_times": self.lap_times.copy(),
            "fastest_lap": self.fastest_lap,
            "lap_progress": self.lap_progress,
            "checkpoints_visited": len(self.visited_cps),
            "episode_steps": self.steps,
            "episode_time": self.steps * self.dt
        }

        return (
            obs,
            float(reward),
            terminated,
            truncated,
            info
        )


    def close(self):
        if self.client is not None:
            if p.isConnected(self.client):
                p.disconnect(self.client)

            self.client = None

        self.world_built = False
        self.car_id = None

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
        obs, info = env.reset()

        print(f"Observation shape: {obs.shape}")
        print(f"Observation type: {obs.dtype}")
        print(f"Minimum pixel value: {obs.min()}")
        print(f"Maximum pixel value: {obs.max()}")

        # Save a sample camera observation
        import matplotlib.pyplot as plt

        plt.imsave(
            "camera_test.png",
            obs[:, :, 0],
            cmap="gray",
            vmin=0,
            vmax=255
        )

        print("Camera observation saved successfully!")

        print("\nVehicle movement test")
        print("W: Accelerate")
        print("A: Steer left")
        print("D: Steer right")
        print("S: Reduce speed")
        print("Ctrl+C: Exit")

        while p.isConnected(env.client):

            keys = p.getKeyboardEvents(
                physicsClientId=env.client
            )

            throttle = -1.0
            steer = 0.0

            if keys.get(ord("w"), 0) & p.KEY_IS_DOWN:
                throttle = 1.0

            if keys.get(ord("s"), 0) & p.KEY_IS_DOWN:
                throttle = -1.0

            if keys.get(ord("a"), 0) & p.KEY_IS_DOWN:
                steer = 0.5

            if keys.get(ord("d"), 0) & p.KEY_IS_DOWN:
                steer = -0.5

            action = np.array(
                [throttle, steer],
                dtype=np.float32
            )

            env._apply_action(action)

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

            time.sleep(env.dt)

    except KeyboardInterrupt:
        print("\nClosing simulation...")

    finally:
        env.close()