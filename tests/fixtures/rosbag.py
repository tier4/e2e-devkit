"""Synthetic ROS 2 bags for the executed-scene tests."""

import pytest

pytest.importorskip("rosbag2_py")
import rosbag2_py
from rclpy.serialization import serialize_message

BASE = 1_700_000_000_000_000_123


def stamp(message, time):
    target = message.header.stamp if hasattr(message, "header") else message.stamp
    target.sec, target.nanosec = divmod(time, 1_000_000_000)
    return message


def topic_metadata(name, type_name):
    fields = {"name": name, "type": type_name, "serialization_format": "cdr"}
    # Jazzy requires id; Humble does not accept that keyword.
    try:
        return rosbag2_py.TopicMetadata(id=0, **fields)
    except TypeError:
        return rosbag2_py.TopicMetadata(**fields)


def write_bag(path, rows):
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("", ""),
    )
    created = set()
    for topic, message, recorded in sorted(rows, key=lambda row: row[2]):
        if topic not in created:
            cls = type(message)
            typename = f"{cls.__module__.split('.')[0]}/msg/{cls.__name__}"
            writer.create_topic(topic_metadata(topic, typename))
            created.add(topic)
        writer.write(topic, serialize_message(message), recorded)
    del writer
    return path
