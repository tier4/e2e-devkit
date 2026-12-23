"""Latency is measured over a fixed span: decoding out, warm-up out, each stage on its own."""

import json
import textwrap

import pytest

from e2e_devkit.cli import main as cli_main
from e2e_devkit.drivers.contract import ModelDriver, SessionDriver
from e2e_devkit.evaluation.latency import LatencyConfig, summarize_spans, time_driver


class Clock:
    """A fake clock in seconds that stages advance by known amounts."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def spend(self, ms):
        self.now += ms / 1e3


class Adapter:
    def __init__(self, clock, calls):
        self.clock, self.calls = clock, calls

    def build_input_batch(self, scenes):
        self.calls.append(scenes[0])
        self.clock.spend(5)
        return {"scene": scenes[0]}

    def convert_output(self, raw, batch):
        self.clock.spend(1)
        return [raw]


class Planner:
    def __init__(self, clock):
        self.clock, self.count = clock, 0

    def plan_batch(self, batch):
        self.count += 1
        # The first call loads the model; warm-up must keep it out of the numbers.
        self.clock.spend(500 if self.count == 1 else 20 + batch["scene"])
        return "plan"


class TimedDriver(ModelDriver):
    def __init__(self, clock):
        self.calls = []
        self.adapter, self.planner = Adapter(clock, self.calls), Planner(clock)


def test_a_planning_driver_is_timed_per_stage_after_warmup():
    clock = Clock()
    driver = TimedDriver(clock)
    spans = time_driver(driver, [0, 2, 4], warmup=2, repeats=2, device="cpu", clock=clock)
    assert driver.calls == [0, 2, 0, 2, 4, 0, 2, 4]  # warm-up cycles the Scenes too
    assert {name: len(values) for name, values in spans.items()} == {
        "inputs": 6,
        "model": 6,
        "outputs": 6,
        "total": 6,
    }
    report = summarize_spans(spans)
    assert report["inputs"]["p50_ms"] == report["inputs"]["max_ms"] == pytest.approx(5)
    assert report["outputs"]["mean_ms"] == pytest.approx(1)
    assert report["model"]["max_ms"] == pytest.approx(24)  # not the 500 ms first call
    assert report["model"]["p50_ms"] == pytest.approx(22)
    assert report["total"]["mean_ms"] == pytest.approx(5 + 22 + 1)


def test_another_driver_is_timed_as_one_span():
    clock = Clock()

    class Opaque(SessionDriver):
        def drive_batch(self, scenes):
            clock.spend(7)

    spans = time_driver(Opaque(), ["a"], warmup=0, repeats=3, device="cpu", clock=clock)
    assert list(spans) == ["drive"] and summarize_spans(spans)["drive"]["p99_ms"] == pytest.approx(
        7
    )


def test_the_command_writes_a_report(tmp_path, monkeypatch):
    import yaml

    (tmp_path / "toy_latency.py").write_text(
        textwrap.dedent(
            """
            import time
            class Source:
                def __init__(self): self.read = []
                def __len__(self): return 10
                def get_scene(self, index, *, fields): return index
                def close(self): pass
            from e2e_devkit.drivers.contract import SessionDriver
            class Opaque(SessionDriver):
                def __init__(self, *, device): super().__init__(); self.device = device
                def drive_batch(self, scenes): time.sleep(0.001)
            """
        )
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    output = tmp_path / "latency.json"
    config = {
        "source": {"factory": "toy_latency:Source"},
        "driver": {"factory": "toy_latency:Opaque"},
        "scenes": 4,
        "warmup": 1,
    }
    path = tmp_path / "latency.yaml"
    path.write_text(yaml.safe_dump(config))
    assert main([str(path), "--output", str(output), "--device", "cpu"]) == 0
    report = json.loads(output.read_text())
    assert report["scenes"] == 4 and report["batch_size"] == 1 and report["device"] == "cpu"
    assert report["spans"]["drive"]["count"] == 4 and report["spans"]["drive"]["p50_ms"] >= 1
    assert report["inference_identity"]["driver"] == {"factory": "toy_latency:Opaque"}
    assert set(report["devkit"]) == {"commit", "dirty", "version"}
    with pytest.raises(ValueError):
        LatencyConfig(source={"factory": "x:y"}, driver={"factory": "x:y"}, output="o", scenes=0)


def test_the_annotated_sample_is_a_valid_configuration():
    from pathlib import Path

    import yaml

    sample = Path(__file__).parents[2] / "docs" / "examples" / "latency.yaml"
    settings = yaml.safe_load(sample.read_text())
    config = LatencyConfig(**settings, output="latency.json")
    assert (config.scenes, config.warmup, config.repeats) == (100, 10, 1)


def main(argv):
    return cli_main(["measure-latency", *argv])
