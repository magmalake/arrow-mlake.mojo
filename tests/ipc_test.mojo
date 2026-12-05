"""Arrow IPC streams: `pixi run test` runs these after the main suite.

The corpus is `sample_arena`, the same sixteen columns the C Data Interface
tests use, so every buffer layout goes through the writer and back through
the reader and is compared with `assert_same_array`. Whether *pyarrow* agrees
is `pixi run verify-ipc`.
"""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from build_arrays import (
    SAMPLE_ROWS,
    add_dictionary,
    colours,
    encoded_arena,
    encoded_text,
    int64_array,
    sample_arena,
    utf8_array,
)
from carrow_check import assert_preorder, assert_same_array
from arrow_mlake.flatbuf import FlatReader
from arrow_mlake import (
    AT_INT32,
    LZ4_FRAME,
    ZSTD,
    IpcCodecs,
    IpcWriter,
    RecordBatch,
    read_ipc_file,
    read_ipc_stream,
    write_ipc_stream,
)


def sample_batch() raises -> RecordBatch:
    var built = sample_arena()
    var b = RecordBatch()
    b.arena = built[0].copy()
    b.roots = built[1].copy()
    b.num_rows = SAMPLE_ROWS
    return b^


def _assert_same_batch(a: RecordBatch, b: RecordBatch, label: String) raises:
    assert_equal(a.num_rows, b.num_rows)
    assert_equal(a.num_columns(), b.num_columns())
    for c in range(a.num_columns()):
        var at = String(label, ".", a.name(c))
        assert_same_array(a.arena, a.roots[c], b.arena, b.roots[c], at)
        assert_preorder(b.arena, b.roots[c], at)


def test_every_layout_round_trips_through_ipc() raises:
    var b = sample_batch()
    var bytes = write_ipc_stream([b.copy()])
    var s = read_ipc_stream(Span(bytes))
    assert_equal(len(s.batches), 1)
    _assert_same_batch(b, s.batches[0], "ipc")


def test_a_stream_holds_several_batches_and_a_schema() raises:
    var b = sample_batch()
    var w = IpcWriter(b)
    for _ in range(3):
        w.write(b)
    var bytes = w^.finish()
    var s = read_ipc_stream(Span(bytes))
    assert_equal(len(s.batches), 3)
    for i in range(3):
        _assert_same_batch(b, s.batches[i], String("batch ", i))
    assert_equal(s.schema.num_columns(), 16)
    assert_equal(s.schema.num_rows, 0)
    for c in range(16):
        assert_equal(String(s.schema.type(c)), String(b.type(c)))
        assert_equal(s.schema.name(c), b.name(c))
        assert_equal(s.schema.column(c).length, 0)


def test_a_schema_alone_is_a_stream() raises:
    var w = IpcWriter(sample_batch())
    var bytes = w^.finish()
    var s = read_ipc_stream(Span(bytes))
    assert_equal(len(s.batches), 0)
    assert_equal(s.schema.num_columns(), 16)


def test_messages_and_bodies_are_8_byte_aligned() raises:
    var bytes = write_ipc_stream([sample_batch()])
    # Walk the framing: every message starts on a multiple of 8.
    var pos = 0
    var messages = 0
    while True:
        assert_equal(pos % 8, 0)
        assert_equal(Int(bytes[pos]), 0xFF)
        var size = 0
        for i in range(4):
            size |= Int(bytes[pos + 4 + i]) << (8 * i)
        if size == 0:
            break
        assert_equal(size % 8, 0)
        messages += 1
        pos += 8 + size
        if messages == 2:
            # The batch's body runs to the end-of-stream marker.
            assert_equal((len(bytes) - 8 - pos) % 8, 0)
            pos = len(bytes) - 8
    assert_equal(messages, 2)


def test_field_ids_and_extensions_travel() raises:
    var b = sample_batch()
    b.arena.nodes[b.roots[0]].field_id = 7
    var bytes = write_ipc_stream([b.copy()])
    var s = read_ipc_stream(Span(bytes))
    assert_equal(Int(s.batches[0].column(0).field_id), 7)
    assert_equal(Int(s.batches[0].column(1).field_id), -1)
    assert_equal(s.batches[0].column(8).type.extension, "arrow.uuid")
    assert_equal(s.schema.column(8).type.extension, "arrow.uuid")


def test_an_empty_batch_round_trips() raises:
    var b = RecordBatch()
    b.roots.append(b.arena.add(int64_array(String("x"), 0, 0, 0)))
    b.roots.append(b.arena.add(utf8_array(String("s"), 0, False)))
    var bytes = write_ipc_stream([b.copy()])
    var s = read_ipc_stream(Span(bytes))
    _assert_same_batch(b, s.batches[0], "empty")


def test_a_batch_that_does_not_match_the_schema_is_refused() raises:
    var w = IpcWriter(sample_batch())
    var other = RecordBatch()
    other.num_rows = 2
    other.roots.append(other.arena.add(int64_array(String("x"), 2, 0, 0)))
    with assert_raises(contains="columns"):
        w.write(other)


def test_a_truncated_stream_is_rejected() raises:
    var bytes = write_ipc_stream([sample_batch()])
    for cut in [5, 20, len(bytes) // 2, len(bytes) - 9]:
        var short = List[UInt8](Span(bytes)[:cut])
        with assert_raises():
            _ = read_ipc_stream(Span(short))


def test_garbage_metadata_is_rejected_not_followed() raises:
    var junk: List[UInt8] = [0xFF, 0xFF, 0xFF, 0xFF, 16, 0, 0, 0]
    for _ in range(16):
        junk.append(0xFF)
    with assert_raises(contains="flatbuf"):
        _ = read_ipc_stream(Span(junk))


struct ToyRle(IpcCodecs):
    """Run-length pairs (count, byte): zeros shrink, varied bytes grow, so a
    batch has buffers stored both compressed and as they are. Only
    `LZ4_FRAME` is accepted, to see the codec number arrive."""

    @staticmethod
    def compress(codec: Int, data: Span[UInt8, _]) raises -> List[UInt8]:
        if codec != LZ4_FRAME:
            raise Error("toy: no codec ", codec)
        var out = List[UInt8]()
        var i = 0
        while i < len(data):
            var j = i
            while j < len(data) and j - i < 255 and data[j] == data[i]:
                j += 1
            out.append(UInt8(j - i))
            out.append(data[i])
            i = j
        return out^

    @staticmethod
    def decompress(
        codec: Int, data: Span[UInt8, _], size: Int
    ) raises -> List[UInt8]:
        if codec != LZ4_FRAME:
            raise Error("toy: no codec ", codec)
        var out = List[UInt8]()
        for k in range(0, len(data), 2):
            for _ in range(Int(data[k])):
                out.append(data[k + 1])
        return out^


def _compressed_stream(b: RecordBatch, batches: Int) raises -> List[UInt8]:
    var w = IpcWriter(b)
    for _ in range(batches):
        w.write[ToyRle](b, codec=LZ4_FRAME)
    return w^.finish()


def test_compressed_batches_round_trip() raises:
    var b = sample_batch()
    var bytes = _compressed_stream(b, 2)
    var s = read_ipc_stream[ToyRle](Span(bytes))
    assert_equal(len(s.batches), 2)
    for i in range(2):
        _assert_same_batch(b, s.batches[i], String("compressed ", i))
    # Compression shrank the stream: the sample's bitmaps and offsets are
    # mostly zeros.
    assert_true(len(bytes) < len(write_ipc_stream([b.copy(), b.copy()])))


def test_a_compressed_stream_needs_a_codec() raises:
    var bytes = _compressed_stream(sample_batch(), 1)
    with assert_raises(contains="compressed (LZ4_FRAME)"):
        _ = read_ipc_stream(Span(bytes))


def test_writing_a_codec_the_codecs_lack_is_refused() raises:
    var b = sample_batch()
    var w = IpcWriter(b)
    with assert_raises(contains="toy: no codec 1"):
        w.write[ToyRle](b, codec=ZSTD)


def _as_file(stream: List[UInt8]) -> List[UInt8]:
    """An IPC file around `stream`: magic, padding, the stream, a stand-in
    footer, its length, the magic again."""
    var out = List[UInt8]()
    for c in "ARROW1".as_bytes():
        out.append(c)
    out.append(0)
    out.append(0)
    for x in stream:
        out.append(x)
    var footer: List[UInt8] = [1, 2, 3, 4, 5, 6, 7, 8]
    for x in footer:
        out.append(x)
    out.append(8)
    out.append(0)
    out.append(0)
    out.append(0)
    for c in "ARROW1".as_bytes():
        out.append(c)
    return out^


def test_an_ipc_file_is_read_through_its_stream() raises:
    var b = sample_batch()
    var plain = _as_file(write_ipc_stream([b.copy()]))
    var f = read_ipc_file(Span(plain))
    assert_equal(len(f.batches), 1)
    _assert_same_batch(b, f.batches[0], "file")
    var packed = _as_file(_compressed_stream(b, 3))
    var g = read_ipc_file[ToyRle](Span(packed))
    assert_equal(len(g.batches), 3)
    _assert_same_batch(b, g.batches[2], "compressed file")


def test_a_stream_is_not_a_file() raises:
    var bytes = write_ipc_stream([sample_batch()])
    with assert_raises(contains="ARROW1"):
        _ = read_ipc_file(Span(bytes))


# ── dictionary and run-end encoded columns ─────────────────────────────────


def encoded_batch(rows: Int) raises -> RecordBatch:
    var built = encoded_arena(rows)
    var b = RecordBatch()
    b.arena = built[0].copy()
    b.roots = built[1].copy()
    b.num_rows = rows
    return b^


def _message_kinds(bytes: List[UInt8]) raises -> List[Int]:
    """The `MessageHeader` tag of every message in a stream, in order:
    1 schema, 2 dictionary batch, 3 record batch."""
    var kinds = List[Int]()
    var pos = 0
    while pos + 8 <= len(bytes):
        var size = 0
        for i in range(4):
            size |= Int(bytes[pos + 4 + i]) << (8 * i)
        if size == 0:
            break
        var r = FlatReader(List[UInt8](Span(bytes)[pos + 8 : pos + 8 + size]))
        var m = r.root()
        kinds.append(r.get_u8(m, 1))
        pos += 8 + size + r.get_i64(m, 3)
    return kinds^


def test_encoded_columns_round_trip_through_ipc() raises:
    var b = encoded_batch(SAMPLE_ROWS)
    var bytes = write_ipc_stream([b.copy()])
    var s = read_ipc_stream(Span(bytes))
    assert_equal(len(s.batches), 1)
    _assert_same_batch(b, s.batches[0], "ipc encoded")
    # d32, d8 and the one inside the struct: three dictionaries, inner ones
    # first, then the batch that points into them.
    var kinds = _message_kinds(bytes)
    assert_equal(len(kinds), 5)
    assert_equal(kinds[0], 1)
    for k in range(1, 4):
        assert_equal(kinds[k], 2)
    assert_equal(kinds[4], 3)
    assert_equal(s.schema.num_columns(), 5)
    for c in range(5):
        assert_equal(String(s.schema.type(c)), String(b.type(c)))
        assert_equal(s.schema.column(c).length, 0)


def test_a_dictionary_every_batch_shares_is_written_once() raises:
    var b = encoded_batch(SAMPLE_ROWS)
    var w = IpcWriter(b)
    for _ in range(3):
        w.write(b)
    var bytes = w^.finish()
    var kinds = _message_kinds(bytes)
    assert_equal(len(kinds), 1 + 3 + 3)
    for k in range(4, 7):
        assert_equal(kinds[k], 3)
    var s = read_ipc_stream(Span(bytes))
    assert_equal(len(s.batches), 3)
    for i in range(3):
        _assert_same_batch(b, s.batches[i], String("shared ", i))


def _one_dictionary_column(words: List[String]) raises -> RecordBatch:
    var b = RecordBatch()
    b.roots.append(add_dictionary(b.arena, String("d"), 6, AT_INT32, words, 0))
    b.num_rows = 6
    return b^


def test_a_dictionary_that_changes_replaces_the_last() raises:
    """Each batch reads against the dictionary in force when it was written,
    and keeps it after a later batch brings another."""
    var first = _one_dictionary_column(colours())
    var other: List[String] = [String("cyan"), String("magenta")]
    var second = _one_dictionary_column(other)
    var w = IpcWriter(first)
    w.write(first)
    w.write(second)
    w.write(second)
    var bytes = w^.finish()
    var kinds = _message_kinds(bytes)
    var want: List[Int] = [1, 2, 3, 2, 3, 3]
    assert_equal(len(kinds), len(want))
    for k in range(len(want)):
        assert_equal(kinds[k], want[k])
    var s = read_ipc_stream(Span(bytes))
    assert_equal(len(s.batches), 3)
    var a = encoded_text(s.batches[0].arena, s.batches[0].roots[0])
    var c = encoded_text(s.batches[2].arena, s.batches[2].roots[0])
    assert_equal(a[0], "red")
    assert_equal(a[2], "blue")
    assert_equal(c[0], "cyan")
    assert_equal(c[1], "magenta")
    assert_equal(c[2], "cyan")


def test_compressed_dictionaries_round_trip() raises:
    var b = encoded_batch(SAMPLE_ROWS)
    var bytes = _compressed_stream(b, 2)
    var s = read_ipc_stream[ToyRle](Span(bytes))
    assert_equal(len(s.batches), 2)
    for i in range(2):
        _assert_same_batch(b, s.batches[i], String("compressed encoded ", i))


def _patch(mut bytes: List[UInt8], old: List[UInt8], new: List[UInt8]) raises:
    """Overwrite the last place `old` appears in `bytes` with `new`."""
    var at = -1
    for i in range(len(bytes) - len(old) + 1):
        var same = True
        for k in range(len(old)):
            if bytes[i + k] != old[k]:
                same = False
                break
        if same:
            at = i
    if at < 0:
        raise Error("patch: the bytes to replace are not in the stream")
    for k in range(len(new)):
        bytes[at + k] = new[k]


def test_a_stream_with_an_index_outside_its_dictionary_is_refused() raises:
    """Read from bytes nobody vouches for, so checked like the C import."""
    var b = _one_dictionary_column(colours())
    var bytes = write_ipc_stream([b.copy()])
    # The indices are 0, 1, 2, 0, 1, 2 as int32; make the fifth one 3.
    var old: List[UInt8] = [0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0]
    var new: List[UInt8] = [0, 0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0]
    _patch(bytes, old, new)
    with assert_raises(contains="index 3 at row 4 of d is outside"):
        _ = read_ipc_stream(Span(bytes))


def test_run_ends_that_do_not_cover_the_rows_are_refused() raises:
    var b = encoded_batch(SAMPLE_ROWS)
    # r32's runs end at 1, 3, 6, 10, 11; a 12 there outruns the 11 rows.
    var bytes = write_ipc_stream([b.copy()])
    var old: List[UInt8] = [6, 0, 0, 0, 10, 0, 0, 0, 11, 0, 0, 0]
    var new: List[UInt8] = [6, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0]
    _patch(bytes, old, new)
    with assert_raises(contains="rows but its runs end at 12"):
        _ = read_ipc_stream(Span(bytes))
    # And the writer refuses to send one in the first place.
    ref r = b.arena.nodes[b.roots[2]]
    b.arena.nodes[r.children[1]].length -= 1
    with assert_raises(contains="5 run ends for 4 values"):
        _ = write_ipc_stream([b.copy()])


def test_a_batch_without_its_dictionary_is_refused() raises:
    """A record batch whose dictionary the stream never sent has indices
    into nothing; it is an error, not an array of them."""
    var b = _one_dictionary_column(colours())
    var whole = write_ipc_stream([b.copy()])
    # Schema, dictionary batch, record batch: drop the middle message.
    var cut = List[UInt8]()
    var pos = 0
    var message = 0
    while pos + 8 <= len(whole):
        var size = 0
        for i in range(4):
            size |= Int(whole[pos + 4 + i]) << (8 * i)
        var end = pos + 8
        if size:
            var r = FlatReader(
                List[UInt8](Span(whole)[pos + 8 : pos + 8 + size])
            )
            end = pos + 8 + size + r.get_i64(r.root(), 3)
        if message != 1:
            cut.extend(Span(whole)[pos:end])
        message += 1
        pos = end
    with assert_raises(contains="uses dictionary 0, which the stream has not"):
        _ = read_ipc_stream(Span(cut))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
