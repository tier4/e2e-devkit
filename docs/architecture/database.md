# DevKit database and storage guide

The `e2e_devkit.database` package owns the catalog of converted T4 scenes and the
audit store of verdicts on them.

| Operation | Command | Python entry point |
|---|---|---|
| Build or refresh the catalog | `t4e2e database catalog build`, `t4e2e database catalog refresh` | [`database.catalog.build.build`](../../e2e_devkit/database/catalog/build.py) |
| Query or verify a published catalog | `t4e2e database catalog sql`, `catalog scenes`, `catalog stats`, `catalog check` | [`database.catalog.query.open_catalog`](../../e2e_devkit/database/catalog/query.py) |
| Build a data list from the catalog | `t4e2e datalist --catalog PATH` | [`database.catalog.datalist.build_catalog_data_list`](../../e2e_devkit/database/catalog/datalist.py) |
| Open, create, inspect or back up the audit store | `t4e2e database audits sql`, `init`, `stats`, `backup` | [`database.audits.connection`](../../e2e_devkit/database/audits/connection.py) |
| Write verdicts about scenes, find the ones that apply to nothing | `t4e2e database audits geometry`, `extent`, `reconcile`; other tools call `new_source` and `add_scene_audits` | [`database.audits.write`](../../e2e_devkit/database/audits/write.py) |

The command group has two branches. Use `database catalog` for Parquet
snapshots and `database audits` for authored SQLite data.

```bash
t4e2e database audits init --db ./audits.sqlite
t4e2e database catalog build --root /path/to/t4_dataset --output-dir ./catalog
t4e2e database catalog stats --catalog ./catalog
```

Use `--db` for the audit store's file and `--catalog` for the catalog pointer.
Run `database catalog build` from the recordings to publish the current
catalog (schema 12). A catalog of another schema is rebuilt, not migrated. `database
catalog prune` removes superseded snapshots of the pointer; wait until the pointer serves
the new snapshot and all readers of the old one have finished.

Keep backups of `audits.sqlite` (store schema 3). A store of another schema version is
refused, not migrated. Read-only inspection and backup warn if the recorded DDL digest differs;
writes require the current one.

```mermaid
flowchart TB
    raw["RAW T4 FILES · source data<br/>Sensors, ego states, annotations and maps"]
    meta["audits.sqlite · verdicts on scenes<br/>Audit verdicts and the batches they came with<br/>Persistent: preserve and back up"]
    catalog["PARQUET CATALOG · derived index<br/>Scenes, frames, boxes and lookup tables<br/>Versioned snapshot: can be rebuilt"]
    query["DUCKDB · read-only query engine<br/>Query Parquet views and a SQLite audit snapshot<br/>Filter and join; no persistent DuckDB database"]
    selection["DATA LIST · selected windows<br/>Scene identity + centre-frame indices"]
    scene["T4Scene · runtime data object<br/>Reader loads selected windows from raw files<br/>Observation + optional reference data"]
    raw -->|Scan and build| catalog
    catalog -->|Read Parquet| query
    meta -->|Read-only snapshot via sqlite3| query
    query -->|Select scenes and frames| selection
    selection -->|Choose windows| scene
    raw -->|Load requested payloads| scene
    style raw fill:#f3f4f6,stroke:#6b7280
    style meta fill:#fff3df,stroke:#b47b25,stroke-width:2px
    style catalog fill:#eef5ff,stroke:#2563eb,stroke-width:2px
    style query fill:#eef5ff,stroke:#2563eb
    style scene fill:#dbeafe,stroke:#2563eb,stroke-width:2px
```

## 1. What each component stores

| Component | Contents | Lifecycle |
|---|---|---|
| **Raw T4 files and maps** | Sensor payloads, ego states, annotations, map geometry and related source artifacts | Source for reading windows and rebuilding the derived catalog |
| **Parquet catalog** | Searchable scene/frame properties, agent boxes and dimension/link tables | Published versioned snapshot; rebuild from source inputs |
| **audits.sqlite** | Verdicts tools wrote about scenes, and the batch each came with | Persistent writable store; loss is not repaired by a catalog rebuild |
| **DuckDB** | Query views over Parquet and registered snapshots of SQLite tables | In-memory query connection; no persistent DuckDB database in this path |
| **Data list** | Selected scene identities and centre-frame indices | Saved selection used by downstream reading, training and evaluation |
| **T4Scene** | One requested driving window, including decoded/requested data | Runtime object; not a database table and not a stored model prediction |

Large camera and LiDAR payloads remain in source files. The catalog carries searchable facts rather than replacing the sensor storage. It does contain some derived geometry and scalar values, such as boxes and ego-state columns; it is more than a list of file paths.

## 2. What is in the Parquet catalog

| Table group | Main tables | Purpose |
|---|---|---|
| Scene and time | `scene`, `frame` | Scene paths, what each Scene states about itself (vehicle, map, annotation source), time coverage, frame timestamps and ego properties |
| Objects and route | `track`, `agent_box`, `route_primitive` | Object tracks, per-frame boxes and route elements |
| Sensors | `scene_camera`, `calibration` | Registered cameras and their calibration |
| Tag resolution | `scene_tag`, `tag_interval`, `tag_value` | Derived mapping from tag intervals to scene/frame spans; with `--tags`, the tag product's intervals and every `key:value` tag |

Some tables may be absent when a build has no rows for them. `agent_box` is partitioned by the scene's annotation source (`human`, `online`, `auto_label`, `simulator`, or `unknown`); `--boxes human|all|none` chooses whose boxes are stored. Parquet relations are not enforced SQL foreign keys; the reader/build logic owns validation.

## 3. What is in SQLite

| Table | Meaning and relationship |
|---|---|
| `meta_source` | One batch a tool wrote: tool, version, who ran it, its own date, the file read, import time and the tool's file-level record |
| `scene_audit` | Per-scene, per-batch verdicts and details, keyed by `scene_dir`; references `meta_source` |
| `metadata_meta` | The DDL digest the store was created with |

SQLite uses WAL for writes; tools write through `database.audits.write`. The catalog query path opens the store read-only and never writes back.

## 4. How the pieces are connected

1. **Build:** find the scenes (directories holding `t4scene/manifest.json`; `--glob` and `--exclude` narrow the walk and are recorded in the manifest) and scan each Scene into published Parquet tables. With `--tags DIR` (repeatable), read every `*.json` under it as a devkit tag set (`e2e_devkit.data.t4.tag_sets`), write its intervals into `tag_interval` / `tag_value`, and link them in `scene_tag` to the frames of each scene of the set's vehicle (`SceneMetadata.vehicle_id`) whose sweep times the interval contains. The build never reads the audit store.
2. **Open:** create an in-memory DuckDB connection and views over the catalog's Parquet files. Parquet data is scanned as needed rather than copied wholesale into memory. `catalog sql`, `--where` and the `Catalog` methods run one statement that reads (`SELECT`, also `WITH`, `FROM`, `DESCRIBE`, `SUMMARIZE` and `SHOW`). Anything else is refused: `COPY`, `CREATE`, `INSTALL`, a second statement, `EXPLAIN` (`EXPLAIN ANALYZE` runs the statement it explains) and a `PIVOT` that does not list its values with `IN`.
3. **Add verdicts:** with `--store`, read `meta_source` and `scene_audit` through `sqlite3`, register them as `meta_source` and `meta_scene_audit`, and the view `verdict` (the newest verdict of each kind on each scene) for `--where` to read. These are snapshots taken at attach time.
4. **Select:** query scene/frame facts and authored decisions to generate a data list.
5. **Read:** the window reader uses that selection to load source payloads and assemble T4Scene. It does not decode the entire dataset merely to choose windows.

A data list is built from a catalog only (`t4e2e datalist --catalog PATH`). `--where` selects scenes (verdicts through `--store`); `--hold-out LIST` (repeatable) drops every scene a list names and records the list's path and SHA-256; `--include-tag KEY:VALUE` (all must be met by an interval overlapping the window) and `--exclude-tag KEY:VALUE` (any match drops) select by tag, at `--tag-scope`, and the manifest records them as `scene_tag_filters`; `--camera-names` takes `none` or an ordered list of channels, checked against the catalog's `scene_camera` channels, and the manifest records `camera_names`.

## 5. Identity and consistency rules

- **Data lists record what each scene looked like when the list was built**: the scene's content digest (`manifest.json`, `scene.pb`, the map file's and the LiDAR pack's size). A T4 Source refuses a list whose scenes have drifted since.
- **Do not use catalog `scene_id` as a permanent external identity.** It is local to a rebuilt catalog. Verdicts use the root-relative `scene_dir`; the root is needed to interpret it.
- **Tags are time intervals, not permanent scene-row references.** They are resolved by time span during a build, onto the scenes of their own vehicle only; `scene_tag` stores that derived mapping, and the tag directories are in the manifest.
- **Cross-store links are application joins.** SQLite cannot enforce a foreign key into Parquet. Authored records may intentionally refer to scenes absent from the currently queried dataset.
- **Catalogs record absolute input paths.** Refresh uses the recorded dataset, globs and tag directories from any working directory.
- **`catalog check` compares the files with the manifest.** It reads every column of every table. It reports a table that cannot be read or that holds another number of rows than the build recorded, rows that name no scene, and a missing `dataset/index.json`.
- **Prune checks snapshot identity.** It removes only published snapshots whose names and manifests identify them as versions of the given catalog pointer. It preserves the version the pointer currently serves.
- **Query snapshots are not live subscriptions.** Reattach/reopen as appropriate to see later authored changes. Use explicit catalog versions and selection identities for reproducibility.

Rebuild the Parquet catalog from the recordings and keep backups of the
authored SQLite store.
