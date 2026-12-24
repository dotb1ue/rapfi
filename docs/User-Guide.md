# Using Rapfi

Rapfi is a Gomoku and Renju engine. A board application displays the game and asks the engine to calculate moves. To try it without installing anything, open [Gomocalc](https://gomocalc.com) in your browser.

[Desktop setup](#desktop-setup) · [First analysis](#first-analysis) · [Comparing moves](#comparing-moves) · [Troubleshooting](#troubleshooting)

## Desktop setup

Download a package from [Releases](https://github.com/dotb1ue/rapfi/releases). Use the instructions for that release when its file names or features differ from this guide. This guide follows the source revision you are reading.

### With YixinBoard

1. On Windows, extract the complete Rapfi + YixinBoard package to a writable folder. Start `Yixin.exe`. Keep the bundled engine, settings and weights together.
2. Choose the rule and board size before placing stones. Start with a 15×15 Freestyle board and the supplied engine settings.
3. Play a few moves or set up a position. Start analysis and look for a suggested move and a line of play. Stop analysis before changing settings.

Use the [Yixin interface guide](https://www.aiexp.info/pages/yixin-docs.html) for board controls and keyboard shortcuts. Some controls target other engines. Availability depends on the GUI and the Rapfi version you installed.

### With another GUI

In [Piskvork](https://github.com/wind23/piskvork_renju) or [qpiskvork](https://github.com/Joker2770/qpiskvork), add the engine executable as a player. Select `pbrain-rapfi.exe` on Windows or `pbrain-rapfi` on Linux and macOS. Leave the command arguments empty for ordinary play.

For a Universal build, choose the package for your operating system and processor architecture. Rapfi selects a supported instruction set at startup. Older packages may offer separate CPU builds. Follow their release notes.

### Check the files

A full package usually includes a configuration and weights. If you only have the executable, see [Building](Building.md#run-the-engine) for how to obtain matching files. The example configuration in this checkout uses this layout.

```text
Rapfi/
  pbrain-rapfi.exe
  config.toml
  model210901.bin
  mix9svqfreestyle_bsmix.bin.lz4
  mix9svqstandard_bs15.bin.lz4
  mix9svqrenju_bs15_black.bin.lz4
  mix9svqrenju_bs15_white.bin.lz4
```

Keep the `.lz4` files compressed. Renju uses a matched pair of weights because the two colors play under different restrictions.

## First analysis

### Choose the rule

The table describes the Mix9sVQ weights listed above. Other exports may cover different board sizes.

| Rule | Winning line | Board sizes covered by these weights |
| --- | --- | --- |
| Freestyle | Five or more | 13×13 through 22×22 |
| Standard | Exactly five | 15×15 |
| Renju | Black has forbidden moves and must make exactly five. White may make an overline. | 15×15 |

Rapfi accepts square boards from 5×5 through 22×22. With the sample setup, alpha-beta can still play using classical evaluation outside neural coverage. To verify NNUE, check the log during the first search. Look for the expected weight path followed by `mix9svq nnue: weight loaded`.

### Read the output

A typical alpha-beta analysis line looks like this.

```text
MESSAGE Depth 4-4 | Eval 509 | Time 1ms | G7 I9 I10
```

- **Depth** describes the search in plies. One ply is one move by either player. The second number gives the selective depth.
- **Eval** is the engine's assessment. In the normal alpha-beta output, a higher score favors the player choosing the root move. It is not a percentage.
- **Time** is the elapsed search time. **Node** and **Speed** in the summary describe search work and throughput. Compare speed on the same position, rules, weights and search mode.
- **G7 I9 I10** is the principal variation, starting with the proposed move. It can change as the engine searches deeper.

## Comparing moves

In the YixinBoard command box, enter `nbest 3` to compare three alternatives. Rapfi divides the search effort among candidates, so the same time budget usually yields less depth. Return to `nbest 1` for ordinary analysis. For direct engine integration, use [`YXNBEST`](Protocol.md#analysis-and-yixinboard-commands).

To study an opening, set up its moves in order and check who plays next. If the GUI supports balance searches, use a target of zero to look for one move or a pair that leaves the position close to even. This answers a different question from finding the strongest move for one side.

For repeated analysis, a [position database](Database.md) can retain evaluations and notes across sessions. Back up older books before allowing writes.

### Adjust the workload

- Start with alpha-beta. To try MCTS, first check that neural weights loaded for this rule and board size. Without them MCTS can report an error and still return a coordinate without searching. Switch back to alpha-beta.
- Increase the thread count gradually. Leave CPU capacity for the GUI and other applications. A larger hash table also needs available memory.
- Pondering lets the engine work during the opponent's turn. Turn it off to reduce background CPU use.
- For shorter games or analysis with a move limit, see [`MAX_MOVES` and `DRAW_RESULT`](Protocol.md#search-controls). Changing the draw result changes the objective of the search.

For persistent settings see [Configuration](Configuration.md). A GUI may apply its own values after the engine starts.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| Running the engine opens a blank terminal | It is waiting for a GUI. Type `ABOUT` and then `END`, or start it from a board application. |
| A release will not start | Check the operating system and architecture. For an older fixed build check CPU support as well. |
| The wrong configuration loads | Check `MESSAGE Load config from`. A file in the working directory takes precedence. See [file lookup](Configuration.md#which-files-are-loaded). |
| NNUE is disabled | Check the rule, board size, file names and export type. Look for the first load error. |
| Moves appear rotated or mirrored | Check the [coordinate mode](Configuration.md#coordinates-and-messages) with an off-center move. |
| CPU use continues after a move | Check whether the GUI enabled pondering. |
| A database will not save | Keep the recovery files and follow the [save error guide](Database.md#if-a-save-fails). |

For a Universal build, run `pbrain-rapfi --cpu-info` in a terminal to check the selected CPU tier. On Windows PowerShell, use `.\pbrain-rapfi.exe --cpu-info`. Follow the [first protocol exchange](Protocol.md#first-exchange) for a short interactive test.

When [reporting a problem](https://github.com/dotb1ue/rapfi/issues/new), include the engine version from `ABOUT`, OS, GUI, rule, board size and steps to reproduce it. Remove private paths from logs before sharing.
