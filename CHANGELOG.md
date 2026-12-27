# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.4] - 2026-12-26

### Changed

- Pins memory-region-mojo 0.2.7, which calls C through the [`libc`](https://github.com/magmalake/libc.mojo) package. Building from source paths needs `libc` on the include path.

## [0.5.3] - 2026-12-25

### Changed

- Pins memory-region-mojo 0.2.6.

## [0.5.2] - 2026-12-21

### Changed

- Builds with pixi-build-mojo 0.3, pinned to `0.3.*`. The package stays a
  precompiled `.mojoc` (`pkg.format = "precompiled"`); 0.3 would otherwise
  ship the sources as a noarch package and reject `pkg.extra-args`.
- Pins memory-region-mojo 0.2.5.

## [0.5.1] - 2026-12-19

### Changed

- Pins lint-mojo 0.2.4, memory-region-mojo 0.2.4.

## [0.5.0] - 2026-12-05

### Added

- Dictionary and run-end encoded arrays (`AT_DICTIONARY`, `AT_RUN_END_ENCODED`), over the C Data Interface and IPC, both ways.

### Fixed

- Docs said `append` on a zero-copy imported list was safe; it overflows. `reserve` or `own_buffers()` first.

## [0.4.3] - 2026-12-02

### Changed

- Pins lint-mojo 0.2.3, memory-region-mojo 0.2.3.

## [0.4.2] - 2026-11-26

### Changed

- Pins lint-mojo 0.2.2, memory-region-mojo 0.2.2.

## [0.4.1] - 2026-11-25

### Changed

- Pins lint-mojo 0.2.1, memory-region-mojo 0.2.1.

## [0.4.0] - 2026-11-20

### Changed

- Pins lint-mojo 0.2.0, memory-region-mojo 0.2.0.

## [0.3.0] - 2026-11-14

### Changed

- **Owning imports don't copy** (morca #454). `ImportedArray.into_batch` and
  `into_arena` (which now consume the `ImportedArray`) and `ImportedStream.next`
  borrow the producer's buffers and release the array once, when the last
  array using them dies (`ArrayData.foreign`). Bools, mid-byte bitmaps and
  non-zero-based offsets are still copied. 6.6 → 0.23 ns per row.
- `export_c` writes `PARQUET:field_id`, nested fields included.

### Added

- **IPC files and compressed batches.** `read_ipc_file` reads the Arrow IPC
  file format, Feather v2 included. Record batch bodies compressed per buffer
  (LZ4 frames or Zstandard, as pyarrow writes them) are read through an
  `IpcCodecs` type the caller supplies, and `IpcWriter.write[C](batch,
  codec=...)` writes them. arrow-mlake still links no codec: the default,
  `NoCodecs`, refuses a compressed batch and names its codec.

## [0.2.1] - 2026-11-02

### Changed

- `array_i64` and the validity copy use typed loads instead of per-row bit
  reads (#14).
- Built against memory-region-mojo 0.1.1, the version the registry serves.
  0.2.0 pinned an earlier memory-region commit, so a consumer resolving both
  from the registry got two memory-region records.

## [0.2.0] - 2026-10-31

### Added

- **Arrow IPC streams** (`arrow_mlake.ipc`, #12): `IpcWriter` and
  `write_ipc_stream` write `RecordBatch`es as an Arrow IPC stream, and
  `read_ipc_stream` reads one back into an `IpcStream` holding the schema and
  every batch. It covers every type `ArrayData` holds, nested to any depth,
  with field nullability, `ARROW:extension:name` and `PARQUET:field_id`.
  Dictionaries, compression, unions, run-end encoding and the view types are
  refused by name. `pixi run verify-ipc` checks it against pyarrow both ways.
- `arrow_mlake.flatbuf`: the FlatBuffers builder from flight.mojo, and a
  bounds-checked `FlatReader`.

## [0.1.2] - 2026-10-24

### Changed

- Built with Mojo 1.2.0, against the layer-1 tins' 1.2.0
  releases. The published 0.1.1 was built with 1.1.0, whose
  precompiled `.mojoc` a 1.2.0 compiler refuses.

## [0.1.1] - 2026-09-26

### Changed

- Built with Mojo 1.1.0. `mojo-compiler` is pinned `==1.1.0` for the package
  build and required `>=1.1.0,<2` at run time, and the `nightly` environment
  tracks Mojo 1.2.0.dev. The published 0.1.0 was built with 1.0.0, whose
  precompiled `.mojoc` a 1.1.0 compiler refuses.
- The C Data Interface export copies each buffer with one `memcpy` instead of
  writing it a byte at a time (#1).

## [0.1.0] - 2026-09-07

### Added

- **The initial extraction from
  [parquet.mojo](https://github.com/magmalake/parquet.mojo) 0.8.0.** The Arrow
  memory layout is not Parquet's, and it lived inside `parquet.mojo` only
  because that is where it was first needed. A second consumer — `lancedb.mojo`,
  which imports Arrow batches from a Rust producer over the C Data Interface —
  would have had to take a binding with zero tin dependencies to nine to get at
  it. Four modules moved out unchanged apart from their imports and their error
  prefixes:
  - `arrow_mlake.arrow` — `ArrowType`, `ArrayData`, `ArrayArena`, the `AT_*`
    type ids and the `TU_*` time units, the validity-bitmap helpers
    (`bit_get`, `bit_set`, `bit_fill_valid`, `bitmap_bytes`) and the unaligned
    typed loads (`load_i32` … `load_f64`, `store_u32`, `store_u64`).
  - `arrow_mlake.carrow` — `export_c`, `ExportedArray`, `CArrowSchema`,
    `CArrowArray`: one array out over the C Data Interface, release callbacks
    and all.
  - `arrow_mlake.carrow_import` — `import_c`, `import_batch_c`,
    `ImportedArray`, `ImportedStream`, `parse_format`: the same interface
    inbound, including `ArrowArrayStream`.
  - `arrow_mlake.batch` — `RecordBatch`, which is `{arena, roots, num_rows}`
    and nothing else, with the typed column accessors (`column_i64`,
    `column_f64`, `column_bool`, `column_str`) and the `array_*` kernels behind
    them. It came from `parquet.reader`, where it was the only thing tangling
    the import side back into Parquet.
- **A test suite that builds its own arrays.** The 34 unit tests construct
  every array by hand against the columnar spec rather than reading a file, so
  the coverage is a property of this library rather than of somebody else's
  decoder: no-validity and with-validity, the three offset widths, all four
  nested shapes, the null type with no buffers at all, and an extension type
  whose name has to travel as C metadata. Both negative controls came across —
  a corrupted buffer the round-trip comparator must report, and a permuted
  arena the layout check must catch and the value check must not.
- **The pyarrow gate** (`pixi run verify-c-import`). pyarrow produces 63 cases
  — arrays, a sliced array, and a `RecordBatchReader` stream — this imports
  them and exports them straight back, and pyarrow compares what it gets with
  what it sent. The producer is one we did not write, which is the point: an
  importer checked only against our own exporter proves the two agree and
  nothing else.

### Notes

- **This tin is a stopgap.** See the README: the community Arrow implementation
  for Mojo is [marrow](https://github.com/kszucs/marrow), which is more complete
  than this and which this should be replaced by as soon as it builds on Mojo
  1.x. Read the API as temporary.
