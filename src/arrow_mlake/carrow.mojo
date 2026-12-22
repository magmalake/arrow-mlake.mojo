"""The Arrow C Data Interface — this library's public output contract.

`export_c` turns one `ArrayData` tree into the two C structs every Arrow
implementation understands:

```c
struct ArrowSchema { const char* format; const char* name; const char* metadata;
                     int64_t flags; int64_t n_children; ArrowSchema** children;
                     ArrowSchema* dictionary; void (*release)(ArrowSchema*);
                     void* private_data; };
struct ArrowArray  { int64_t length; int64_t null_count; int64_t offset;
                     int64_t n_buffers; int64_t n_children; const void** buffers;
                     ArrowArray** children; ArrowArray* dictionary;
                     void (*release)(ArrowArray*); void* private_data; };
```

Each export is **two** allocations — one for the whole schema tree, one for the
whole array tree — laid out as: the structs, then the pointer arrays, then the
format and name strings and the metadata blocks, then copies of every buffer.
The root's `private_data` is the base of its block and its `release` frees the
lot; children carry a release that only clears itself, because a consumer
releases the root and the root owns everything. Both callbacks are `abi("C")`,
so they can be called from C, Python or Rust.

A dictionary array's one child goes out as the `dictionary` of both structs
rather than among their children, in the same block and under the same
release. A run-end encoded array's two children go out named `run_ends` and
`values`, as the format requires, whatever they are called in the arena.

Buffers are copied rather than borrowed, which is what makes the export
outlive the `RecordBatch` it came from and makes `ExportedArray` safe to hand
to a runtime that will release it whenever it likes.

```mojo
var e = export_c(batch.arena, batch.roots[0])
print(e.array, e.schema)   # two addresses, ready for _import_from_c
e.into_raw()               # hand ownership to the consumer
```

`arrow_mlake.carrow_import` is the other direction — a foreign `ArrowSchema`
and `ArrowArray` read back into an `ArrayData`, and `ArrowArrayStream`
iterated — and it implements the consumer's half of the same release
convention.
"""

from std.memory import unsafe_memset
from std.sys.info import size_of
from memory_region import BumpAllocator, HeapRegion

from arrow_mlake.arrow import (
    AT_BINARY,
    AT_BOOL,
    AT_DICTIONARY,
    AT_INT16,
    AT_INT32,
    AT_INT64,
    AT_LARGE_BINARY,
    AT_LARGE_LIST,
    AT_LARGE_UTF8,
    AT_LIST,
    AT_MAP,
    AT_NULL,
    AT_RUN_END_ENCODED,
    AT_STRUCT,
    AT_UTF8,
    ArrayArena,
    ArrayData,
    run_end,
)

comptime ARROW_FLAG_DICTIONARY_ORDERED: Int64 = 1
comptime ARROW_FLAG_NULLABLE: Int64 = 2


@fieldwise_init
struct CArrowSchema(Copyable, Movable):
    """The C `ArrowSchema`, field for field. Pointers are held as addresses."""

    var format: Int
    var name: Int
    var metadata: Int
    var flags: Int64
    var n_children: Int64
    var children: Int
    var dictionary: Int
    var release: Int
    var private_data: Int


@fieldwise_init
struct CArrowArray(Copyable, Movable):
    """The C `ArrowArray`, field for field. Pointers are held as addresses."""

    var length: Int64
    var null_count: Int64
    var offset: Int64
    var n_buffers: Int64
    var n_children: Int64
    var buffers: Int
    var children: Int
    var dictionary: Int
    var release: Int
    var private_data: Int


def release_array(
    p: Pointer[CArrowArray, MutUnsafeUntrackedOrigin]
) abi("C") -> None:
    """Free the whole exported array tree. `private_data` is the block."""
    var block = p[].private_data
    p[].release = 0
    if block != 0:
        var base = Pointer[UInt64, MutUnsafeUntrackedOrigin](
            unsafe_from_address=block
        )
        base.unsafe_free()


def release_schema(
    p: Pointer[CArrowSchema, MutUnsafeUntrackedOrigin]
) abi("C") -> None:
    """Free the whole exported schema tree."""
    var block = p[].private_data
    p[].release = 0
    if block != 0:
        var base = Pointer[UInt64, MutUnsafeUntrackedOrigin](
            unsafe_from_address=block
        )
        base.unsafe_free()


def release_child_array(
    p: Pointer[CArrowArray, MutUnsafeUntrackedOrigin]
) abi("C") -> None:
    """A child is owned by its root; releasing one only marks it released."""
    p[].release = 0


def release_child_schema(
    p: Pointer[CArrowSchema, MutUnsafeUntrackedOrigin]
) abi("C") -> None:
    p[].release = 0


def n_buffers_for_type(i: Int) -> Int:
    """How many buffers an `ArrowArray` of this type id must carry.

    The export writes this many and `arrow_mlake.carrow_import` rejects a
    producer that sends any other number, so the count is stated once rather
    than twice.
    """
    if i == AT_NULL or i == AT_RUN_END_ENCODED:
        return 0
    if i == AT_STRUCT:
        return 1
    if i == AT_LIST or i == AT_LARGE_LIST or i == AT_MAP:
        return 2
    if (
        i == AT_UTF8
        or i == AT_BINARY
        or i == AT_LARGE_UTF8
        or i == AT_LARGE_BINARY
    ):
        return 3
    return 2


def n_buffers_for(a: ArrayData) -> Int:
    return n_buffers_for_type(a.type.id)


def _align8(n: Int) -> Int:
    return (n + 7) & ~7


struct _Block(Movable):
    """One export's bytes, carved front to back.

    A thin shim over `memory_region.BumpAllocator` so the export keeps its own
    vocabulary. What the library adds is the distinction the C Data Interface
    forces on us: `take` hands back an **offset**, and `address_of` turns one
    into a pointer for the moment a value has to be written into a
    `CArrowArray` — which is the only place an address belongs, because it is
    the only place the consumer is guaranteed to be this process.

    Anywhere that distinction does not matter, an offset is the better thing
    to hold: it is what a region mapped somewhere else can still resolve.
    """

    var bump: BumpAllocator[HeapRegion]

    def __init__(out self, size: Int):
        self.bump = BumpAllocator[HeapRegion](HeapRegion(size))
        # Zeroed for the same reason it always was: the tail of a buffer whose
        # source list is short is read by the consumer, and padding between
        # buffers should not be whatever the allocator left there.
        # Before anything is claimed, so the whole region rather than a span.
        unsafe_memset(
            ptr=self.bump.unsafe_ptr(0), value=0, count=self.bump.region.size()
        )

    def __init__(out self, *, deinit move: Self):
        self.bump = move.bump^

    def address(self) -> Int:
        """Where the block starts in this process."""
        return self.bump.region.base()

    def take(mut self, n: Int) raises -> Int:
        """Claim `n` bytes; returns their offset from the block's start."""
        return self.bump.claim(n)

    def address_of(self, offset: Int) -> Int:
        """`offset` as a pointer value, for storing in a C structure."""
        return self.bump.unsafe_address(offset)

    def into_raw(deinit self) -> Int:
        """The bytes are the consumer's now — its release callback frees them.

        Spelled rather than implied: the export used to end by dropping the
        block, which read like a free and was the opposite of one.
        """
        return self.bump^.into_raw()

    def close(deinit self):
        """Give the bytes back, for an export that did not finish."""
        self.bump^.close()

    def words(
        ref self, offset: Int, count: Int
    ) -> Span[Int64, origin_of(self.bump)]:
        """`count` 8-byte words at `offset`: a view that borrows the block.

        The C Data Interface lays its structs out as Int64 fields, which is
        this file's business rather than the allocator's.
        """
        return self.bump.span[DType.int64](offset, count)

    def put_padded[
        dtype: DType, //
    ](mut self, src: Span[Scalar[dtype], _], nbytes: Int) raises -> Int:
        """Claim `nbytes` and copy as much of `src` as fits into them.

        A source shorter than the buffer Arrow expects leaves zeros behind
        it, which the block was filled with. Returns the offset.
        """
        var at = self.take(nbytes)
        var n = min(len(src), nbytes // size_of[Scalar[dtype]]())
        if n:
            self.bump.span[dtype](at, n).copy_from(src[:n])
        return at

    def put_bytes(mut self, data: Span[UInt8, _]) raises -> Int:
        return self.bump.append(data)

    def put_cstring(mut self, text: StringSpan) raises -> Int:
        var b = text.as_bytes()
        var at = self.take(len(b) + 1)
        var dest = self.bump.span[DType.uint8](at, len(b) + 1)
        if len(b):
            dest[: len(b)].copy_from(b)
        dest[len(b)] = 0
        return at


def _metadata_bytes(a: ArrayData) -> List[UInt8]:
    """Arrow's C metadata encoding: `n`, then (`len`, key, `len`, value)*.

    Carries `ARROW:extension:name` and `PARQUET:field_id` (when the field has
    an id), which is where pyarrow and the importer look for them.
    """
    var out = List[UInt8]()
    var keys = List[String]()
    var vals = List[String]()
    if a.type.extension:
        keys.append(String("ARROW:extension:name"))
        vals.append(a.type.extension.copy())
    if a.field_id >= 0:
        keys.append(String("PARQUET:field_id"))
        vals.append(String(a.field_id))
    if not keys:
        return out^
    _put_i32(out, Int32(len(keys)))
    for i in range(len(keys)):
        _put_i32(out, Int32(keys[i].byte_length()))
        out.extend(keys[i].as_bytes())
        _put_i32(out, Int32(vals[i].byte_length()))
        out.extend(vals[i].as_bytes())
    return out^


def _put_i32(mut out: List[UInt8], v: Int32):
    var u = UInt32(v)
    for k in range(4):
        out.append(UInt8((u >> UInt32(8 * k)) & 0xFF))


def _validity_bytes(a: ArrayData) -> Int:
    if a.null_count == 0:
        return 0
    return (a.length + 7) // 8


def _values_bytes(a: ArrayData) -> Int:
    var i = a.type.id
    if i == AT_BOOL:
        return (a.length + 7) // 8
    if (
        i == AT_UTF8
        or i == AT_BINARY
        or i == AT_LARGE_UTF8
        or i == AT_LARGE_BINARY
    ):
        return len(a.values)
    if (
        i == AT_STRUCT
        or i == AT_LIST
        or i == AT_LARGE_LIST
        or i == AT_MAP
        or i == AT_NULL
        or i == AT_RUN_END_ENCODED
    ):
        return 0
    if i == AT_DICTIONARY:
        return a.type.index_width() * a.length
    return a.type.fixed_width() * a.length


def _offsets_bytes(a: ArrayData) -> Int:
    var i = a.type.id
    if i == AT_UTF8 or i == AT_BINARY or i == AT_LIST or i == AT_MAP:
        return 4 * (a.length + 1)
    if i == AT_LARGE_UTF8 or i == AT_LARGE_BINARY or i == AT_LARGE_LIST:
        return 8 * (a.length + 1)
    return 0


def _collect(arena: ArrayArena, root: Int, mut order: List[Int]):
    """Depth-first order of an array and its children, parents first."""
    var stack: List[Int] = [root]
    while len(stack):
        var node = stack.pop()
        order.append(node)
        ref kids = arena.nodes[node].children
        for k in range(len(kids)):
            stack.append(kids[len(kids) - 1 - k])


def _check_encoded(arena: ArrayArena, order: List[Int]) raises:
    """A dictionary or run-end encoded array is shaped as its type says.

    Both keep what a plain array holds in buffers in children instead, so a
    wrong child is a consumer reading the wrong memory; it is refused here.
    """
    for node in order:
        ref a = arena.nodes[node]
        if a.type.id == AT_DICTIONARY:
            if len(a.children) != 1:
                raise Error(
                    "arrow_mlake.carrow: dictionary array ",
                    a.name,
                    " needs one child, its dictionary; it has ",
                    len(a.children),
                )
            if a.type.index_width() == 0:
                raise Error(
                    "arrow_mlake.carrow: dictionary array ",
                    a.name,
                    "'s index type is not an integer",
                )
            if len(a.values) < a.type.index_width() * a.length:
                raise Error(
                    "arrow_mlake.carrow: dictionary array ",
                    a.name,
                    " has fewer indices than rows",
                )
        elif a.type.id == AT_RUN_END_ENCODED:
            if len(a.children) != 2:
                raise Error(
                    "arrow_mlake.carrow: run-end encoded array ",
                    a.name,
                    " needs two children, run ends and values; it has ",
                    len(a.children),
                )
            ref ends = arena.nodes[a.children[0]]
            ref vals = arena.nodes[a.children[1]]
            var id = ends.type.id
            if id != AT_INT16 and id != AT_INT32 and id != AT_INT64:
                raise Error(
                    (
                        "arrow_mlake.carrow: run ends are int16, int32 or"
                        " int64, not "
                    ),
                    ends.type,
                )
            if ends.null_count != 0 or a.null_count != 0:
                raise Error(
                    "arrow_mlake.carrow: run-end encoded array ",
                    a.name,
                    " has nulls outside its values",
                )
            if ends.length != vals.length:
                raise Error(
                    "arrow_mlake.carrow: run-end encoded array ",
                    a.name,
                    " has ",
                    ends.length,
                    " run ends for ",
                    vals.length,
                    " values",
                )
            var covered = 0
            if ends.length:
                covered = run_end(ends, ends.length - 1)
            if covered != a.length:
                raise Error(
                    "arrow_mlake.carrow: run-end encoded array ",
                    a.name,
                    " has ",
                    a.length,
                    " rows but its runs end at ",
                    covered,
                )


def _c_names(
    arena: ArrayArena, order: List[Int], index: Dict[Int, Int]
) raises -> List[String]:
    """Each node's field name as C sees it, in `order`: its own, except the
    children of a run-end encoded array, which the format names."""
    var names = List[String]()
    for node in order:
        names.append(arena.nodes[node].name.copy())
    for node in order:
        ref a = arena.nodes[node]
        if a.type.id == AT_RUN_END_ENCODED and len(a.children) == 2:
            names[index[a.children[0]]] = String("run_ends")
            names[index[a.children[1]]] = String("values")
    return names^


struct ExportedArray(Movable):
    """An exported pair of C structs, still owned by Mojo until `into_raw`."""

    var array: Int
    """Address of the `ArrowArray`."""
    var schema: Int
    """Address of the `ArrowSchema`."""
    var _owned: Bool

    def __init__(out self, array: Int, schema: Int):
        self.array = array
        self.schema = schema
        self._owned = True

    def __init__(out self, *, deinit move: Self):
        self.array = move.array
        self.schema = move.schema
        self._owned = move._owned

    def into_raw(mut self) -> Tuple[Int, Int]:
        """Give the two structs to the consumer; they must release them."""
        self._owned = False
        return (self.array, self.schema)

    def release(mut self):
        if not self._owned:
            return
        self._owned = False
        var a = Pointer[CArrowArray, MutUnsafeUntrackedOrigin](
            unsafe_from_address=self.array
        )
        if a[].release != 0:
            release_array(a)
        var s = Pointer[CArrowSchema, MutUnsafeUntrackedOrigin](
            unsafe_from_address=self.schema
        )
        if s[].release != 0:
            release_schema(s)

    def __deinit__(deinit self):
        self.release()


def _export_schema(
    arena: ArrayArena, root: Int, order: List[Int]
) raises -> Int:
    var n = len(order)
    var index = Dict[Int, Int]()
    for i in range(n):
        index[order[i]] = i
    var names = _c_names(arena, order, index)
    # Size the block.
    var size = n * 72  # nine 8-byte words per ArrowSchema
    for i in range(n):
        ref a = arena.nodes[order[i]]
        size += _align8(len(a.children) * 8)
        size += _align8(a.type.format().byte_length() + 1)
        size += _align8(names[i].byte_length() + 1)
        var md = _metadata_bytes(a)
        if len(md):
            size += _align8(len(md))
    var blk = _Block(size + 64)
    var structs = blk.take(n * 72)
    for i in range(n):
        ref a = arena.nodes[order[i]]
        var encoded = a.type.id == AT_DICTIONARY
        var kids = 0 if encoded else len(a.children)
        var kidptr = 0
        if kids:
            kidptr = blk.take(kids * 8)
        var fmt = blk.put_cstring(a.type.format())
        var nm = blk.put_cstring(names[i])
        var md = _metadata_bytes(a)
        var mdp = 0
        if len(md):
            mdp = blk.put_bytes(Span(md))
        var w = blk.words(structs + i * 72, 9)
        # Pointers from here on: a consumer of the C Data Interface reads
        # these in this process, so offsets have to become addresses.
        w[0] = Int64(blk.address_of(fmt))
        w[1] = Int64(blk.address_of(nm))
        w[2] = Int64(blk.address_of(mdp)) if mdp else 0
        w[3] = ARROW_FLAG_NULLABLE if a.nullable else 0
        if encoded and a.type.ordered:
            w[3] |= ARROW_FLAG_DICTIONARY_ORDERED
        w[4] = Int64(kids)
        w[5] = Int64(blk.address_of(kidptr)) if kids else 0
        w[6] = 0
        if encoded:
            w[6] = Int64(blk.address_of(structs + index[a.children[0]] * 72))
        w[7] = 0
        w[8] = Int64(blk.address()) if i == 0 else 0
        _store_schema_release(blk.address_of(structs + i * 72), i == 0)
        if kids:
            var kp = blk.words(kidptr, kids)
            for k in range(kids):
                kp[k] = Int64(
                    blk.address_of(structs + index[a.children[k]] * 72)
                )
    var addr = blk.address_of(structs)
    # The consumer owns the bytes from here; its release callback frees them.
    _ = blk^.into_raw()
    return addr


comptime SchemaReleaseFn = def(
    Pointer[CArrowSchema, MutUnsafeUntrackedOrigin]
) thin abi("C") -> None
comptime ArrayReleaseFn = def(
    Pointer[CArrowArray, MutUnsafeUntrackedOrigin]
) thin abi("C") -> None


def _store_schema_release(struct_addr: Int, is_root: Bool):
    """Write the `release` function pointer into a C `ArrowSchema` (word 7)."""
    var slot = Pointer[SchemaReleaseFn, MutUnsafeUntrackedOrigin](
        unsafe_from_address=struct_addr + 56
    )
    slot[] = release_schema if is_root else release_child_schema


def _store_array_release(struct_addr: Int, is_root: Bool):
    """Write the `release` function pointer into a C `ArrowArray` (word 8)."""
    var slot = Pointer[ArrayReleaseFn, MutUnsafeUntrackedOrigin](
        unsafe_from_address=struct_addr + 64
    )
    slot[] = release_array if is_root else release_child_array


def _export_array(arena: ArrayArena, root: Int, order: List[Int]) raises -> Int:
    var n = len(order)
    var index = Dict[Int, Int]()
    for i in range(n):
        index[order[i]] = i
    var size = n * 80  # ten 8-byte words per ArrowArray
    for node in order:
        ref a = arena.nodes[node]
        size += _align8(len(a.children) * 8)
        size += _align8(n_buffers_for(a) * 8)
        size += _align8(_validity_bytes(a)) + 8
        size += _align8(_offsets_bytes(a)) + 8
        size += _align8(_values_bytes(a)) + 8
    var blk = _Block(size + 64)
    var structs = blk.take(n * 80)
    for i in range(n):
        ref a = arena.nodes[order[i]]
        var encoded = a.type.id == AT_DICTIONARY
        var kids = 0 if encoded else len(a.children)
        var nbuf = n_buffers_for(a)
        var kidptr = 0
        if kids:
            kidptr = blk.take(kids * 8)
        var bufptr = 0
        if nbuf:
            bufptr = blk.take(nbuf * 8)
        var bp = blk.words(bufptr, nbuf)
        if nbuf > 0:
            # buffer 0 is always validity, NULL when there are no nulls
            if a.null_count > 0:
                var at = blk.put_padded(Span(a.validity), _validity_bytes(a))
                bp[0] = Int64(blk.address_of(at))
            else:
                bp[0] = 0
        var slot = 1
        var ob = _offsets_bytes(a)
        if ob > 0:
            # Both lists are already native-endian, and the C Data Interface
            # hands over native-endian buffers, so each goes over as its own
            # elements. An offsets buffer is `length + 1` wide and a short
            # source list leaves zeros behind it, which is what the block
            # gives.
            var at: Int
            if ob == 8 * (a.length + 1):
                at = blk.put_padded(Span(a.large_offsets), ob)
            else:
                at = blk.put_padded(Span(a.offsets), ob)
            bp[slot] = Int64(blk.address_of(at))
            slot += 1
        var vb2 = _values_bytes(a)
        if slot < nbuf:
            if vb2 > 0:
                var at = blk.put_padded(Span(a.values), vb2)
                bp[slot] = Int64(blk.address_of(at))
            else:
                bp[slot] = Int64(blk.address_of(blk.take(1)))
            slot += 1
        var w = blk.words(structs + i * 80, 10)
        w[0] = Int64(a.length)
        w[1] = Int64(a.null_count)
        w[2] = 0
        w[3] = Int64(nbuf)
        w[4] = Int64(kids)
        w[5] = Int64(blk.address_of(bufptr)) if nbuf else 0
        w[6] = Int64(blk.address_of(kidptr)) if kids else 0
        w[7] = 0
        if encoded:
            w[7] = Int64(blk.address_of(structs + index[a.children[0]] * 80))
        w[8] = 0
        w[9] = Int64(blk.address()) if i == 0 else 0
        _store_array_release(blk.address_of(structs + i * 80), i == 0)
        if kids:
            var kp = blk.words(kidptr, kids)
            for k in range(kids):
                kp[k] = Int64(
                    blk.address_of(structs + index[a.children[k]] * 80)
                )
    var addr = blk.address_of(structs)
    # The consumer owns the bytes from here; its release callback frees them.
    _ = blk^.into_raw()
    return addr


def export_c(arena: ArrayArena, root: Int) raises -> ExportedArray:
    """Export one array of an arena over the Arrow C Data Interface."""
    var order = List[Int]()
    _collect(arena, root, order)
    _check_encoded(arena, order)
    var schema = _export_schema(arena, root, order)
    var array = _export_array(arena, root, order)
    return ExportedArray(array, schema)
