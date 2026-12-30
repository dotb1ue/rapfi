# Configuring Rapfi

Start with the `config.toml` and weights from the same release. For a source build, use the [Networks revision](Building.md#run-the-engine) recorded by this checkout. Copy the sample before experimenting. **Edit existing TOML tables in place.** Two declarations of a populated table such as `[general]` can prevent startup.

[Files](#which-files-are-loaded) · [Resources](#threads-and-memory) · [Coordinates](#coordinates-and-messages) · [Weights](#evaluation-and-weights) · [Search](#search-settings) · [Database](Database.md#settings)

## Which files are loaded?

For the default `config.toml`, Rapfi checks the process working directory first, then the directory containing the executable. A GUI can start Rapfi in a different working directory. Look for `MESSAGE Load config from` at startup.

To select a file explicitly, pass its absolute path. Here is a PowerShell example.

```powershell
.\pbrain-rapfi.exe --config "C:\Rapfi\analysis.toml"
```

Without an explicit file, a build with an internal configuration can use it when no external file is found. An explicit `--config` disables that fallback. A broken external configuration needs to be fixed. Check `[requirement] min_version` if the error says the configuration requires a newer engine.

For **relative weight paths**, the first existing file wins in this order.

1. Process working directory.
2. Directory of the loaded external configuration.
3. Directory of the executable.

Even an absolute `--config` can pick up a same-named weight in the working directory. Use absolute weight paths to compare two versions unambiguously. In TOML, single quotes preserve Windows backslashes, as in `binary_file = 'C:\Rapfi\model210901.bin'`.

Restart the engine after editing. A GUI can send [runtime settings](Protocol.md#search-controls) after startup, including thread and memory limits. Check the GUI if a value seems to have no effect.

## Threads and memory

For a four-worker analysis session with a 256 MiB transposition table, change these two values in `[general]`. Leave the other entries intact.

```toml
[general]
default_thread_num = 4
default_tt_size_kb = 262144
```

| Setting | How to choose |
| --- | --- |
| `default_thread_num` | Initial worker count. The sample uses 1. In a threaded build, 0 asks for the hardware thread count. Leave capacity for other applications. |
| `default_tt_size_kb` | Initial search memory in KiB. The sample uses 32,768 (32 MiB). For alpha-beta this sizes the transposition table. |
| `memory_reserved_mb` | Amount in MiB to subtract when a manager supplies `INFO MAX_MEMORY`. Allow space for weights, threads and other data. |

These settings do not impose a process-wide memory limit. Database maintenance workers have [separate settings](Database.md#settings).

## Coordinates and messages

Set `coord_conversion_mode` under `[general]` to match the GUI. If using a bundle, try its supplied settings first. Test an off-center move to spot a rotation or reflection that the center square would hide.

| Mode | Incoming `x,y` on a board of size `n` |
| --- | --- |
| `"none"` | `x, y` (Piskvork) |
| `"X_flipY"` | `x, n-1-y` |
| `"flipY_X"` | `y, n-1-x` (YixinBoard preset) |

`message_mode` accepts `"normal"`, `"brief"`, `"ucilike"` and `"none"`. Use `"normal"` to diagnose loading or search problems. UCI-like messages still use the [Gomoku command protocol](Protocol.md).

Keep `reload_config_each_move` off for normal play. Enabling it reloads the configuration before searches and can reopen the database. `clear_hash_after_config_loaded` requests a clear after successful loading.

## Evaluation and weights

The sample uses classical tables and a neural evaluator. Keep the classical file even when using NNUE. For a classical-only setup, keep `[model]` and remove the entire `[model.evaluator]` section and its weight entries.

```toml
[model]
binary_file = "model210901.bin"

[model.evaluator]
type = "mix9svq"

[[model.evaluator.weights]]
weight_file = "mix9svqfreestyle_bsmix.bin.lz4"

[[model.evaluator.weights]]
weight_file = "mix9svqstandard_bs15.bin.lz4"

[[model.evaluator.weights]]
weight_file_black = "mix9svqrenju_bs15_black.bin.lz4"
weight_file_white = "mix9svqrenju_bs15_white.bin.lz4"
```

The double brackets add entries to a list. Rapfi tries entries in order for the current board size and rule. For separate black and white networks, put both files in one entry as shown for Renju. Keep compressed files intact. If you replace a network, check that the type, dimensions, rule and board size are supported by the build and the exported file.

| `type` | Expected export |
| --- | --- |
| `"mix9s"` / `"mix9svq"` | Dense Mix9s / quantized-codebook Mix9sVQ |
| `"mix10"` | Dense Mix10 |
| `"mix10vq"` | Compact Mix10VQ, including compatible Dictionary exports |
| `"ort"` | A compatible ONNX model in a build with ONNX Runtime enabled |

This table describes loaders. A release ships a particular subset of weights. A training checkpoint such as `.pt` must be exported with the [trainer](https://github.com/dotb1ue/pytorch-nnue-trainer) before use. Renaming a file does not convert it.

Start a search for the desired rule. `Evaluator set to mix9svq` confirms the configuration choice. Check the subsequent weight path and `weight loaded` message to verify actual use. If no compatible weight is found, the neural evaluator can be disabled. Use `message_mode = "normal"` to inspect the log.

### Draw settings

For a network with win/draw/loss output, leave `draw_ratio = 1.0` and `draw_black_winrate = 0.5` for ordinary analysis. Reducing `draw_ratio` scales the predicted draw probability. `draw_black_winrate` allocates the removed portion between Black and White. To specify how a game is adjudicated, use [`INFO DRAW_RESULT`](Protocol.md#search-controls) instead.

## Search settings

In `[search]`, `default_searcher = "alphabeta"` selects the usual depth-based search. Set it to `"mcts"` to try Monte Carlo tree search. **MCTS requires a working neural evaluator for the chosen rule and board size.** Use alpha-beta for classical-only play. Compare modes at a fixed time limit, as one depth unit does not represent the same work in both searches.

The sample's `max_search_depth` caps alpha-beta depth. A GUI can impose tighter limits. Keep the supplied `[search.timectl]` settings unless you are testing a time-management change.

### MCTS settings

In `[search]`, `max_num_visits_per_playout` limits the number of visits a worker can request in one batch. The default is 100. The engine treats values below 1 as 1.

For a positive `INFO HASH_SIZE` budget in KiB, Rapfi reserves one sixteenth by default for the VCF transposition table, with a minimum of 1 KiB and a maximum of 8192 KiB. The search graph uses the remainder. Allocations in progress can briefly exceed the target. Allow additional memory for network weights and worker boards.

In `[search]`, `num_node_table_shards_power_of_two` accepts integers from 0 to 16. The default of 6 gives 64 independently locked shards. Rapfi may use fewer shards for small budgets. Changes take effect when the graph is rebuilt.

### Candidate range

`[general] default_candidate_range` controls how broadly Rapfi generates candidate moves. The GUI may override it with `INFO CAUTION_FACTOR`.

| Protocol value | TOML value |
| --- | --- |
| 0 | `"square2"` |
| 1 | `"square2_line3"` |
| 2 | `"square3"` |
| 3 | `"square3_line4"` (sample) |
| 4 | `"square4"` |
| 5 | `"full_board"` |

A wider range allows more distant candidates and can reduce search depth at a fixed time. Full-board generation does not disable search pruning.
