"""Reject empty, skipped or failed tests in required integration suites."""

import sys
import xml.etree.ElementTree as ET


def check_report(path):
    cases = list(ET.parse(path).getroot().iter("testcase"))
    if not cases:
        raise SystemExit("Required suite did not execute any tests")
    incomplete = [
        f"{case.get('classname', '')}::{case.get('name', '')}"
        for case in cases
        if any(case.find(status) is not None for status in ("skipped", "failure", "error"))
    ]
    if incomplete:
        raise SystemExit("Required tests did not pass:\n" + "\n".join(incomplete))


if __name__ == "__main__":
    check_report(sys.argv[1])
