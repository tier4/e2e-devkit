"""Private writable copies of a shared, read-only catalog and its source tree."""

import json
import shutil

from e2e_devkit.database.catalog.publish import MANIFEST_NAME


def clone_catalog(root, catalog, destination):
    copied_root = destination / "root"
    copied_catalog = destination / "catalog"
    copied_version = destination / catalog.resolve().name
    shutil.copytree(root, copied_root)
    shutil.copytree(catalog.resolve(), copied_version)
    copied_catalog.symlink_to(copied_version.name)
    manifest_path = copied_version / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text())
    manifest["root"] = str(copied_root)
    manifest_path.write_text(json.dumps(manifest))
    return copied_root, copied_catalog
