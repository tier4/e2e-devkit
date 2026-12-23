"""Serve a Devkit Driver as an egodriver policy while CARLA owns the world clock."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Any

from t4scene import T4Scene
from t4scene.autoware import register_regulatory_elements
from t4scene.data.array_ops import to_numpy
from t4scene.protobuf import MapResourceStore, from_proto
from t4scene.protobuf import t4_scene_pb2 as pb

from e2e_devkit.common.extras import require_extra
from e2e_devkit.drivers.contract import BindsMapResources, DecisionRequest, Driver, observation
from e2e_devkit.drivers.controllers.contract import validate_command
from e2e_devkit.maps.resources import read_map_resource


def required_history(driver: Driver) -> int:
    """History rows needed for live input, including one row to measure sample spacing."""
    controller = driver.controller_info
    return max(
        1,
        driver.requirements.history_frames,
        controller.requirements.history_frames if controller is not None else 0,
    )


@contextmanager
def serving_driver(
    driver: Driver,
    *,
    map_dir: Path,
    on_attempt_start: Callable[[], None] | None = None,
    on_plan: Callable[[T4Scene], None] | None = None,
) -> Iterator[str]:
    """Serve one CARLA case on loopback, reporting policy errors even if the runner continues."""
    controller = driver.controller_info
    requirements = [driver.requirements]
    if controller is not None:
        requirements.append(controller.requirements)
    if (
        driver.sensors.cameras
        or driver.sensors.lidar
        or any(req.fields & {"cameras", "lidar"} for req in requirements)
    ):
        raise ValueError("the CARLA Driver bridge does not support camera or LiDAR inputs")
    if any(req.future_frames or "model_data" in req.fields for req in requirements):
        raise ValueError(
            "the CARLA Driver bridge only supplies live observations, not future rows or model_data"
        )
    minimum_history = required_history(driver)

    transport = require_extra("carla_driver_interface.driver")
    server = require_extra("carla_driver_interface.server")
    base_driver: Any = transport.BaseDriver
    register_regulatory_elements()

    class Policy(base_driver):
        """Connect CARLA policy sessions to the Devkit's T4Scene inputs and outputs."""

        name = driver.name
        map_format = "t4"

        def __init__(self):
            """Keep the case's native maps and serialize access to the Driver."""
            self.map_dir = str(map_dir)
            self.map_store = MapResourceStore(max_maps=1)
            self.map_key = None
            self.active_map = None
            self.lock = Lock()
            self.session_id: str | None = None
            self.has_plan = False
            self.closed = False
            self.failure: Exception | None = None
            self.produced_output = False
            if isinstance(driver, BindsMapResources):
                driver.bind_map_resources(self.osm_resource)

        def record_failure(self, error):
            """Keep the first policy error for the case launcher."""
            if self.failure is None:
                self.failure = error

        def on_session_start(self, session):
            """Open the Driver's matching rollout session."""
            with self.lock:
                if self.closed:
                    raise RuntimeError("CARLA policy is closed")
                try:
                    if self.session_id is not None:
                        raise RuntimeError("a CARLA case serves one rollout attempt at a time")
                    # ACS replaces the previous attempt and its verdict on a retry.
                    self.failure = None
                    self.produced_output = False
                    if on_attempt_start is not None:
                        on_attempt_start()
                    driver.start_session(session.uuid)
                    self.session_id = session.uuid
                    self.has_plan = False
                except Exception as error:
                    self.record_failure(error)
                    raise

        def on_session_close(self, session):
            """Close the Driver's matching rollout session."""
            with self.lock:
                if session.uuid != self.session_id:
                    return
                self.session_id = None
                try:
                    driver.close_session(session.uuid)
                except Exception as error:
                    self.record_failure(error)
                    raise

        def close(self):
            """Close sessions left open by a failed process, after the RPC server stops."""
            with self.lock:
                self.closed = True
                if self.session_id is not None:
                    try:
                        driver.close_session(self.session_id)
                    except Exception as error:
                        self.record_failure(error)
                self.session_id = None
                if isinstance(driver, BindsMapResources):
                    try:
                        driver.bind_map_resources(_no_osm_resource)
                    except Exception as error:
                        self.record_failure(error)

        def osm_resource(self, scene_id):
            """Return the runner's OSM for the Scene currently being planned."""
            if self.active_map is None or self.active_map[0] != scene_id:
                return None
            resource = self.map_store.resource(self.active_map[1])
            return resource if resource.encoding == pb.MapResource.LANELET2_OSM else None

        def drive(self, context):
            """Run the decisions due at this simulation tick."""
            with self.lock:
                if context.session.uuid != self.session_id:
                    raise RuntimeError("CARLA policy session is closed")
                try:
                    return self.run_tick(context)
                except Exception as error:
                    self.record_failure(error)
                    raise

        def run_tick(self, context):
            """Plan on the planning grid and control on the control grid."""
            renderer = context.renderer_data
            if renderer is None or not renderer.t4_scene:
                raise ValueError("CARLA sent no T4Scene; run ACS with driver.t4_scene=true")
            message = pb.T4Scene.FromString(renderer.t4_scene)
            resource_id = self.register_map(message, context.map)
            scene = from_proto(message, map_resources=self.map_store)
            if scene.current_index != len(scene.timestamps_ns) - 1:
                raise ValueError("CARLA policy observations must be history-only T4Scenes")
            # Even a stateless Driver may read the interval from the first two real rows.
            if scene.current_index < minimum_history:
                return transport.DriveResult()
            scene = observation(scene).reanchor()
            session_id = context.session.uuid
            result = transport.DriveResult()
            # ACS omits decisions when planning and control share one clock.
            if controller is not None and renderer.HasField("decisions"):
                request = DecisionRequest(
                    plan=renderer.decisions.plan, control=renderer.decisions.control
                )
            else:
                request = DecisionRequest(control=controller is not None)
            if request.plan:
                driver.requirements.validate(scene)
                if on_plan is not None:
                    on_plan(scene)
            if resource_id is not None:
                self.active_map = (scene.scene_metadata.scene_id, resource_id)
            try:
                (output,) = driver.drive_batch([scene], [session_id], requests=[request])
            finally:
                self.active_map = None
            # A custom Driver can implement the protocol without SessionDriver.
            if request.plan != (output.planning is not None):
                raise ValueError("CARLA planning reply does not match the requested tick")
            expect_control = request.control and (self.has_plan or request.plan)
            if expect_control != (output.control is not None):
                raise ValueError("CARLA control reply does not match the requested tick")
            if output.planning is not None:
                plan = to_numpy(output.planning, detach=True, copy_arrays=False)
                plan.validate()
                if plan.timestamp_ns != int(scene.timestamps_ns[scene.current_index]):
                    raise ValueError("CARLA requires a fresh plan at the current Scene anchor")
                result.planning_output = plan.to_proto(validate=False).SerializeToString()
                self.has_plan = True
            if output.control is not None:
                validate_command(output.control, int(scene.timestamps_ns[scene.current_index]))
                result.control_output = output.control.to_proto(validate=False).SerializeToString()
            self.produced_output |= bool(
                result.control_output if controller is not None else result.planning_output
            )
            return result

        def register_map(self, message, map_files):
            """Register the exact map referenced by the Scene, sharing it across the case."""
            if not message.HasField("map"):
                return None
            key = message.map.sha256
            if map_files is None:
                raise ValueError("CARLA T4Scene refers to a map but ACS sent no map set")
            if key != self.map_key:
                self.map_store.register(read_map_resource(map_files.path, key))
                self.map_key = key
            return key

    policy = Policy()
    try:
        with server.serving(policy, host="127.0.0.1", port=0) as port:
            yield f"127.0.0.1:{port}"
    finally:
        policy.close()
    if policy.failure is not None:
        raise RuntimeError(
            f"CARLA policy {driver.name!r} failed: {policy.failure}"
        ) from policy.failure
    if not policy.produced_output:
        if controller is not None:
            raise RuntimeError(
                f"CARLA controller {controller.name!r} returned no command for the case"
            )
        raise RuntimeError(f"CARLA policy {driver.name!r} returned no plan for the case")


def _no_osm_resource(_scene_id):
    """Release the per-case map lookup from a Driver shared by subsequent cases."""
