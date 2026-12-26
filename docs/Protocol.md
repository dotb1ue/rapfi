# Engine protocol

Run `pbrain-rapfi` without a subcommand. A GUI or match manager writes commands to standard input and reads replies from standard output. Flush each line and keep reading while the engine searches.

Rapfi uses the [Piskvork / Gomocup protocol](https://plastovicka.github.io/protocl2en.htm) and implements [Yixin extensions](https://github.com/accreator/Yixin-protocol). This guide covers the differences and additional controls most useful to clients. For GUI instructions see the [user guide](User-Guide.md).

## First exchange

Here `>` marks input and `<` marks a reply. Omit the prefixes on the wire. With the default coordinate convention, `7,7` is the center of a 15×15 board. Startup and search messages have been omitted.

```text
> START 15
< OK
> INFO RULE 0
> INFO MAX_DEPTH 1
> BEGIN
< 7,7
> END
```

- Commands are case-insensitive. Use one command per line. `INFO` settings normally have no acknowledgement. `ABOUT` returns engine identification.
- Expect diagnostic lines, including `MESSAGE`, before a result. Handle `ERROR` separately. If MCTS reports that the evaluator is disabled, discard any following coordinate. It is not a search result. Restore the position after correcting the settings.
- A normal move reply updates the engine's board. Send only the opponent's next move with `TURN`. To replace the entire position, use `BOARD` or `YXBOARD`.
- Wait for the reply before sending another request. During a foreground search, Rapfi drops ordinary commands. `STOP` or `YXSTOP` requests a stop. Drain the result before continuing. `END` terminates the session. A synchronous single-thread build cannot process a stop while it is searching.

## Boards and rules

| Command | Rapfi behavior |
| --- | --- |
| `START n` | Start an empty square board, side 5–22. Neural weights can support a narrower range. |
| `RECTSTART w,h` | Returns an error. Rectangular play is unsupported. |
| `INFO RULE n` | Select a rule using the table below. Changing rules resets an existing game. |
| `RESTART` | Clear the current board. Wait for `OK`. |
| `BEGIN` | Ask Rapfi to play first on an empty board. |
| `TURN x,y` | Add the opponent's move and search for a reply. |
| `TAKEBACK x,y` | Undo the last ply. Rapfi reads the coordinates but does not verify them against that ply. |
| `BOARD` | Read a position through `DONE` and search. |
| `YXBOARD` | Read the same format without requesting a move. |
| `SWAP2BOARD` | Handle a Swap2 opening. A reply can be `SWAP` or a sequence of coordinates. |

| `INFO RULE` | Game |
| --- | --- |
| 0 | Freestyle |
| 1 | Standard (exact five) |
| 4 or 2 | Renju. Prefer 4 for Gomocup clients. |
| 5 or 6 | Freestyle with Swap1 or Swap2, respectively |

The base protocol assigns bit 2 to continuous play. Rapfi accepts 2 as the Yixin alias for Renju. Treat these values as complete codes. Unknown rule IDs produce an error and reset the rule to Freestyle.

### Load a position for analysis

Use zero-based coordinates with `coord_conversion_mode = "none"`. Send stones in play order, Black first. The third field is relative to the engine, with 1 for its own stones and 2 for the opponent's. Field 3 (wall) is ignored. Rapfi treats the first non-wall entry as Black. A pass is `-1,-1` in move coordinates. Consecutive passes are invalid.

```text
START 15
INFO RULE 0
INFO MAX_DEPTH 4
YXBOARD
7,7,1
8,7,2
DONE
YXNBEST 3
```

Wait for `OK` after `START`. Here Rapfi plays Black. `YXNBEST` starts the search and the chosen move is played. To compare search settings on the same position, send the position again. For ordinary play, replace `YXBOARD` with `BOARD` and omit `YXNBEST 3`.

## Search controls

Send each `INFO name value` on its own line while idle. Rapfi ignores unknown options. Missing, malformed or extra values for `TIME_LEFT` and `TIME_INCREMENT` count as zero to avoid reusing a stale clock. For other options, a missing value, a malformed number, an unsupported search type or an extra field leaves the setting unchanged.

Set search type before applying its memory budget. For example, `INFO SEARCH_TYPE alphabeta` selects the default search.

| Name | Value and effect |
| --- | --- |
| `TIMEOUT_TURN`, `TIMEOUT_MATCH`, `TIME_LEFT` | Milliseconds per turn, for the match, and remaining in the match. Refresh `TIME_LEFT` before a turn. |
| `TIME_INCREMENT` | Milliseconds credited after a move. Send 0 to disable increment planning. |
| `MAX_MEMORY` | Bytes. Rapfi subtracts the configured memory reserve from the search budget. |
| `HASH_SIZE` | KiB for the searcher. No reserve is subtracted. |
| `THREAD_NUM` | Worker count, at least 1. Here 0 becomes 1, unlike the config setting. |
| `MAX_DEPTH`, `START_DEPTH` | Maximum and initial iterative search depths. |
| `MAX_NODE` | Search node limit. Use 0 to remove this limit. |
| `PONDERING`, `PONDER` | 1 enables background thinking where supported, 0 disables it. |
| `SEARCH_TYPE` | `alphabeta` or `mcts`. MCTS requires a compatible neural evaluator. Switching clears search state. |
| `SHOW_DETAIL` | 0 none, 1 real-time, 2 detailed, 3 both. |
| `STRENGTH` | Alpha-beta playing strength, 0–100. Use 100 for unrestricted play. |
| `CAUTION_FACTOR` | Candidate range, from 0 to 5. See [range names](Configuration.md#candidate-range). |
| `MAX_MOVES` | Move limit. A nonpositive value removes it. |
| `DRAW_RESULT` | 0 draw, 1 Black wins, 2 White wins. |
| `EVALUATOR_DRAW_BLACK_WINRATE`, `EVALUATOR_DRAW_RATIO` | Draw valuation and draw scaling, each clamped to 0–1. |

For games with an increment, send `INFO TIME_INCREMENT` once per game. The next search applies a pending setting even if it was sent before `START` or `INFO RULE`. A new game, restart or change of rule or opening clears the active increment. After setup, send `INFO TIME_LEFT` before each move, including credits already earned. Rapfi forecasts future credits but never adds them to the reported balance.

Ordinary full-strength, single-worker alpha-beta games with native NNUE, one PV and equal positive turn and match limits can use this clock. It requires a fresh finite balance and a positive increment. Analysis, pondering, swap or balance decisions, database searches, move filters, candidate-range overrides and explicit depth or node limits use the ordinary schedule. Eligible searches can complete two passes at the same reported integer depth. If the sole legal candidate blocks the opponent's only immediate five, the search can return after one scored pass.

For compatibility, Rapfi consumes `GAME_TYPE`, `THREAD_SPLIT_DEPTH`, `CHECKMATE`, `NBESTSYM`, `VCTHREAD` and `FOLDER` without changing search behavior.

## Analysis and YixinBoard commands

| Command | Effect |
| --- | --- |
| `YXSHOWINFO` | Report GUI capabilities and enter YixinBoard mode. |
| `YXNBEST n` | Search up to `n` principal variations. The GUI shortcut is `nbest n`. |
| `YXSEARCHDEFEND` | Request a broad multi-variation search for defenses. |
| `YXBALANCEONE score` | Search for one move near the requested evaluation. |
| `YXBALANCETWO score` | Search for a pair of moves. Both coordinates appear on one line. |
| `YXBLOCK` / `YXBLOCKUNDO` | Exclude or restore root moves. Follow with `x,y` entries and finish with `DONE`. |
| `YXBLOCKRESET` | Clear the list of excluded moves. |
| `YXSHOWFORBID` | Report forbidden points for Black as `FORBID` followed by a space, two digits per coordinate component and a final period. |
| `YXHASHCLEAR` / `YXSHOWHASHUSAGE` | Clear the transposition table or inspect its use. |
| `RELOADCONFIG path` | Reload settings from a configuration file. |

Balance takes one signed integer in the range −6000 to 6000. Start with 0 for an even position. For example, `YXBALANCEONE 0` seeks a balanced move instead of maximizing the evaluation. Use alpha-beta for these examples.

## Database access

Start a board and select the rule first. `INFO USEDATABASE 1` opens the configured book if needed. Use 0 to detach it. `YXSETDATABASE path` selects a book, `YXSAVEDATABASE` saves it and `INFO DATABASE_READONLY 1` disables automatic search writes. See [database compatibility](Database.md#use-a-book) before saving a legacy book.

Position queries read a **move history** of `x,y` pairs in order, followed by `DONE`. Unlike `BOARD`, there is no third field. They replace the current board.

```text
YXQUERYDATABASEONE
7,7
8,7
DONE
```

With a book attached, look for `MESSAGE DATABASE ONE` followed by the numeric label, value, depth and bound. A stored result can also include a display label.

| Query | Data |
| --- | --- |
| `YXQUERYDATABASETEXT` | Position comment |
| `YXQUERYDATABASEALL` | Child evaluations and board annotations |
| `YXQUERYDATABASEALLT` | Child information plus the position comment |

`YXQUERYDATABASEALL` ends with `MESSAGE DATABASE DONE`. The `ALLT` variant then sends the comment. On a writable book, either can register a missing non-root position. For editing, import/export and branch maintenance, see the [database console](Database.md#database-console). Its command names and input formats differ from the engine protocol.

The [protocol handler](../Rapfi/command/gomocup.cpp) and [database handlers](../Rapfi/command/dbcommand.cpp) cover the remaining GUI commands. Diagnostic trace output can change between builds.
