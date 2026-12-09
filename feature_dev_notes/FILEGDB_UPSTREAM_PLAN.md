# FileGDB upstream plan (low priority)

Status 2026-12-09: **held back, last in the upstream queue**, after every performance and feature PR
in [UPSTREAM_PR_QUEUE.md](UPSTREAM_PR_QUEUE.md). Upstream interest is confirmed: opengeos/terrio
issue #1590 (read-only OpenFileGDB driver proposal), maintainer reply "That would be a great
addition. PR is welcome." The fork keeps its FileGDB module regardless (see
[FORK_MAINTAINED_FEATURES.md](FORK_MAINTAINED_FEATURES.md)).

## Decisions (owner, 2026-12-09)

| Question | Decision |
|---|---|
| Scope | Reader first, then a native writer, as two PRs in sequence |
| Validation | GDAL only: round trips against GDAL's OpenFileGDB driver, registered in `scripts/conformance.py` (Esri's FileGDB API not used in CI) |
| Fixtures | Synthetic `.gdb` generated at test time by GDAL; GDAL autotest fixtures under their licence, attributed; one or two small public-agency geodatabases, licence recorded in `REUSE.toml`. Nothing ArcGIS-made is committed |
| Writer bar before its PR | **Open** - to decide before writer work starts (candidates: any CRS instead of EPSG:2278 with `.horizon` generated or omitted; Z/M; coded/range domains and `.atx` attribute indexes; all curves and multipatch) |

## IP notes (not legal advice)

- The format is proprietary; GDAL has read it since 1.11 (2014) and written it since 3.6 (2022)
  under MIT, distributed widely. The fork's code is translated from GDAL's
  `ogr/ogrsf_frmts/openfilegdb` with copyright and SPDX attribution kept.
- Esri publishes its File Geodatabase C++ API (`Esri/file-geodatabase-api`) under Apache-2.0.
- Avoid: implying Esri endorsement (use "File Geodatabase" / "OpenFileGDB" descriptively); copying
  Esri SDK code or headers; committing data created in ArcGIS under unclear terms.
- Other open-source readers: GDAL OpenFileGDB (C++, MIT, read/write), fileGDB.js (MIT, read),
  mraad/FileGDB (Scala, Apache-2.0, read), geonative-filegdb (Rust crate, read). No pure-Rust writer
  found.

## PR 1: reader and `OpenFileGDB` vector driver

1. Fresh branch on current upstream main; port `filegdb/{mod,table,geometry,shape,varint,spatial_index}.rs`
   and `drivers/vector/filegdb.rs`. `GdbWriter` stays out (or `pub(crate)` test-only).
2. Feature `filegdb` in upstream's `default` (upstream has no `drivers` group); excluded from wasm.
3. Re-apply the ~15 hooks by hand: `formats.rs` (`VectorDriver::FileGDB`, aliases `filegdb`/`gdb`),
   `drivers/vector/mod.rs`, `dataset.rs` (`list_layers_native`, `read_vector_local`, `select_layers`,
   write fallback to GDAL), `inspection.rs`, `memory.rs`, CLI `convert.rs`.
4. Tests: GDAL-generated synthetic fixtures at test time (points, lines, polygons with holes, Z/M,
   every field type 0-16, nulls, large tables, spatial index present/absent, deleted rows), GDAL
   autotest fixtures, one public-agency geodatabase; compressed tables and `.atx` documented as
   unsupported with a clean GDAL fallback.
5. Conformance: register a GDAL comparison in `scripts/conformance.py` (features, attributes,
   geometry WKB, CRS, extents, layer list).
6. REUSE/SPDX headers naming the GDAL source files and version; `NOTICE` and
   `docs/acknowledgements.md`; no `CHANGELOG.md` edit; Python/JS docs for the new driver.
7. Fork CI on gpt-cmdr/terrio-upstream, then a regular PR with maintainer edits on.

## PR 2: native writer (after PR 1 merges and the writer bar is decided)

- Generalize CRS (remove `ESRI_WKT_2278`, `GeometryDef::epsg_2278()`, `HORIZON_2278`); wire the writer
  as the native `.gdb` write path for CLI and Python instead of GDAL.
- Validate every written file by GDAL read-back in conformance; record ArcGIS Pro observations as
  observations, not guarantees.
- Keep the fork's EPSG:2278 behaviour working for CLB consumers throughout.
