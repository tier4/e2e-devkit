"""Read a map resource file, checking it is the one asked for."""

from pathlib import Path

from t4scene.protobuf import t4_scene_pb2 as pb


def read_map_resource(path: Path, sha256: str) -> pb.MapResource:
    """The resource stored at ``path``, which must be the map ``sha256`` names."""
    resource = pb.MapResource.FromString(Path(path).read_bytes())
    if resource.sha256 != sha256:
        raise ValueError(f"{path}: the map resource is not {sha256}")
    return resource


def read_osm_companion(root: Path, companion: str) -> pb.MapResource:
    """The Lanelet2 OSM resource ``companion`` of the dataset stored under ``root``."""
    path = root / "maps" / f"{companion}.pb"
    resource = read_map_resource(path, companion)
    if resource.encoding != pb.MapResource.LANELET2_OSM:
        raise ValueError(f"{path}: companion map resource must be OSM")
    return resource
