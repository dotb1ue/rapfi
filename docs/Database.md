# Position databases

Rapfi can store analysis, game results and comments for later searches. A position is identified by its rule, dimensions, stones of each color and side to move. Transpositions and symmetric positions can share a record. A book from a different rule or with unreliable evaluations can change the moves Rapfi plays.

[Use a book](#use-a-book) · [Database console](#database-console) · [Migration](#migration) · [YXDB file format](#yxdb-file-format)

## Use a book

**Keep an independent copy before editing a legacy Yixin database.** The first save that writes changes upgrades it to YXDB V2, even with compression disabled. This can happen on close. Older engines may reject V2 or silently misread it. An explicit `DBFLUSH` can also persist a pending repair, even if you have not edited the book. For example, Rapfi repairs a legacy null label with a value or text to an undetermined label. Rotating backups can replace the old copy.

1. In YixinBoard, open a book or create a new one. Enable database use for analysis.
2. Start with read-only search when inspecting someone else's book. This prevents automatic search writes. It does not make explicit editing commands safe.
3. Look up a known position. Check the stored evaluation and annotations before allowing new results to be recorded. Automatic recording depends on the thresholds under `[database.search]`.
4. Save and check for success before closing or moving the book.

### Settings

Edit the existing tables in `config.toml`. Add a table only if it is absent. These settings open a compressed YixinDB book at startup with read-only search.

```toml
[database]
type = "yixindb"
url = "analysis.db"
enable_by_default = true

[database.search]
readonly_mode = true

[database.yixindb]
compressed_save = true
compression_level = 3
save_on_close = true
num_backups_on_save = 2
ignore_corrupted = false
```

Use an absolute `url` if a GUI changes the working directory. With `enable_by_default = false` the GUI can still open a book. Keep `ignore_corrupted = false` when checking an unfamiliar file so errors are visible.

- `compression_level` ranges from 0 to 12. Levels 0–2 favor speed and 3–12 use LZ4HC. Level 0 still compresses. Set `compressed_save = false` for raw output. These settings apply to saves after opening the book.
- `num_backups_on_save` controls the rotating `_bak<N>` copies. Zero disables rotation.
- `[database.maintenance]` controls branch copying and deletion independently of search threads. The defaults are `default_threads = 0` (hardware concurrency) and `max_threads = 16`. Use `default_threads = 1` for serial maintenance.

### If a save fails

Keep the book open if possible. Read the error and check the file location, free space and permissions. A record error can also mean an invalid key or text longer than 65,530 bytes. Preserve any `.tmp` and `.replace.bak` files until recovery is complete.

| Save result | Meaning |
| --- | --- |
| `unchanged` | This attempt did not replace the primary file. |
| `restored` | A previous version was restored. |
| `unconfirmed` | Replacement occurred but confirmation failed. |
| `uncertain` | The final state of the files is unresolved. |

For the last two cases, keep copies of all candidates before retrying. A failed save can leave pending changes even if a complete new file is visible.

## Database console

A full build provides a separate interactive console. Start with a fresh file in a writable directory. The commands below assume the executable is on your path. On Windows you can use `.\pbrain-rapfi.exe`.

```sh
pbrain-rapfi database --url demo.db --yixindb-compressed-save=false
```

Enter one command per line. This example writes two positions with a stone on the same square. The second position starts with a black pass.

```text
PUTBOARD freestyle 15 15 h8
BOARDSET label "(none)" value 42 depth 6 bound exact text "First move"
BOARDGET
PUTBOARD freestyle 15 15 --h8
BOARDSET label "(none)" text "After a pass"
CURRENTKEY
DBFLUSH
QUIT
```

`(none)` means the result is undetermined. The first `BOARDGET` should show value 42 and depth 6. The second position has a white stone and Black to move. Use `(empty)` to clear the history. Consecutive passes are invalid. The `--` pass notation belongs to `PUTBOARD` history.

| Task | Console commands |
| --- | --- |
| Inspect | `CURRENTBOARD`, `CURRENTKEY`, `BOARDGET`, `DBSIZE` |
| Edit | `BOARDSET`, `BOARDDEL`, or `KEYGET` / `KEYSET` / `KEYDEL` with an explicit key |
| Copy a branch | `DBSPLIT --url "branch.db"` saves the destination. Existing destination records are retained. |
| Merge another book | `DBMERGE --url "other.db"` reads an existing source into the open book. |
| Exchange with RenLib | `LIBTODB` imports a library and `DBTOLIB` exports one. PASS annotations can change representation. |
| Save | `DBFLUSH`, then check the result before `QUIT` |

Splitting and branch deletion normally follow alternating play. `DBSPLITPASS` and `DBDELETEALLPASS` also consider positions reachable structurally with passes. This can include a position with identical stones and the opposite side to move. Selection uses stone sets, without checking game legality. Test on a copy before deleting data.

For scripts, pass commands separated by semicolons in `--commands`. Run `pbrain-rapfi database --help` for options. The console opens the book named by `--url` with its own storage options. It does not attach the default GUI book.

| Console option | Default |
| --- | --- |
| `--type` | `yixindb` |
| `--yixindb-compressed-save` / `--yixindb-compression-level` | `true` / `3` |
| `--yixindb-save-on-close` / `--yixindb-backup-on-save` | `true` / `true` (one backup) |
| `--yixindb-ignore-corrupted` | `false` |
| `--database-threads` / `--database-max-threads` | Loaded maintenance settings |

Opening options on `DBMERGE` apply to its source and those on `DBSPLIT` to its destination. For both commands, use double quotes for paths with spaces.

## Migration

### Make a V2 copy of a legacy book

Close other writers. Keep the original and its backups untouched. Work on a **copy** named `legacy.db` in a separate directory and choose a **new** destination. If recovery files exist, copy them with the book, preserving their names. Opening a book can restore or remove a `.replace.bak` file even with `save_on_close` disabled.

```sh
pbrain-rapfi database --url migrated.db --yixindb-save-on-close=false
```

```text
DBMERGE --url legacy.db --yixindb-save-on-close=false
DBFLUSH
QUIT
```

Check both the merge and flush results. Reopen the copy and inspect some known positions before relying on it. Legacy text decoding uses `database.legacy_file_code_page`. Disabling compression cannot convert V2 back to legacy.

### Try native RapfiDB storage

RapfiDB is an **experimental** disk-backed format. Earlier experimental RDB files are incompatible. Keep the manifest, lock, write-ahead log (WAL) and segment files together. Close all writers before moving, backing up or exporting a book.

To select this backend, replace the storage settings in your configuration.

```toml
[database]
type = "rapfidb"
url = "analysis.rdb"
enable_by_default = false

[database.rapfidb]
memory_mib = 512
```

The minimum budget is 128 MiB. This controls storage-owned memory and excludes the OS file cache and mapped-file residency. The console equivalent is `--type rapfidb --rapfidb-memory-mib 512`. `DBFLUSH` and close synchronize writes to the WAL. Compaction normally happens automatically. `DBCOMPACT` requests it explicitly.

To convert, use a fresh destination for each command. Here `--url` always names the **native** book. Keep its lock file in place for export.

```sh
pbrain-rapfi database --import-yxdb demo.db --url converted.rdb
pbrain-rapfi database --export-yxdb exported.db --url converted.rdb
```

Import accepts raw legacy or V2 files, or one complete LZ4 frame with a content checksum and no trailing bytes. It keeps the first instance of duplicate keys. Export includes committed WAL changes and writes compressed YXDB V2 by default. Conversion does not overwrite existing destinations or accept `--commands`.

## YXDB file format

This section describes the files Rapfi writes today. Tools that only read the original Yixin format need to recognize the V2 header before decoding any keys.

### Container and records

Decompress the LZ4 frame first if present. Raw and compressed files use the same logical stream. Integers are little-endian and lengths count bytes.

```text
u32 record_count                         includes metadata
repeat record_count times
    u16 key_length
    byte[key_length] key
    u16 payload_length
    byte[payload_length] payload
```

The first record has key `00 00 00`. Its payload starts with five zero bytes followed by these two UTF-8 lines separated by a single LF, with no final LF.

```text
charset="UTF-8"
format_version=2
```

Legacy databases may contain a charset record without a version. A tagged V2 key requires the version declaration.

### Position key

The first three bytes are `tag, width, height`. The low nibble of `tag` gives the rule (0 Freestyle, 1 Standard, 2 Renju). The high nibble selects the layout.

| Layout | After the first three bytes | Color split and turn |
| --- | --- | --- |
| 0, legacy | Coordinate pairs | Use the compact split and turn calculation below, counting a pass as an entry. |
| 1, V2 compact | Coordinate pairs | With `n` stones, Black has `ceil(n/2)`. Black moves next if `n` is even. |
| 2, V2 extended | `u16 state`, then coordinate pairs | `state = 2 × black_count + turn`, where turn is 0 for Black or 1 for White. |

A legacy key may contain one `FF FF` pair at the end of either color block. Count it when deriving the color split and side to move, then remove it.

Each stone is a zero-based `x, y` pair in two bytes. Black stones come first, then white, each group ordered by `x * 32 + y`. Rapfi uses the smallest equivalent orientation under board symmetry. V2 stores the position after passes without storing the history. The console example produces these keys.

```text
10 0F 0F 07 07        Black at h8, White to move
20 0F 0F 00 00 07 07  White at h8, Black to move
```

For ordering, compare rule, width, height, stone count, stone bytes, black count and turn in that order. Comparing the encoded keys byte by byte can give a different order. See [key comparison](../Rapfi/database/dbstorage.h).

### Record payload

A V2 placeholder has length zero and only registers the key. An ordinary record has a five-byte prefix followed by optional text.

| Offset | Field | Meaning |
| --- | --- | --- |
| 0 | `i8 label` | `-1` undetermined, `w` win, `l` loss, `d` draw, `!` forced move, `x` blocked move |
| 1 | `i16 value` | Evaluation from the side to move |
| 3 | `i16 depth_bound` | Arithmetic shift right by two for depth. Low two bits give 0 none, 1 upper, 2 lower, 3 exact. |
| 5 | UTF-8 text | Exactly `payload_length - 5` bytes, at most 65,530 bytes |

Win and loss labels describe the player who moved **into** this position. A winning move can therefore have a negative value for the side now to move. The example's depth 6 and exact bound encode as `1B 00`.

Read text by length. The writer adds no NUL terminator. An optional `@BTXT@` section holds board annotations. A backspace byte (`08`) separates it from a following comment. Preserve this section when editing comments.

For legacy short payloads, label normalization and exact validation rules, see the [reader](../Rapfi/database/yxdbwire.h), [writer](../Rapfi/database/yxdbformat.cpp) and [annotation handling](../Rapfi/database/dbtypes.cpp).
