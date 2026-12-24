<div align="center">
  <img src="Logo.png" alt="Rapfi">
  <h3>Rapfi</h3>
  A free and open-source Gomoku and Renju engine.
  <br>
  <br>

  [Download](https://github.com/dotb1ue/rapfi/releases/latest)
  ·
  [Play online](https://gomocalc.com)
  ·
  [User guide](docs/User-Guide.md)
  ·
  [Discussions](https://github.com/dotb1ue/rapfi/discussions)
  ·
  [Discord](https://discord.gg/7kEpFCGdb5)
  <br>

  [![Build](https://img.shields.io/github/actions/workflow/status/dotb1ue/rapfi/rapfi.yml?branch=master&style=for-the-badge&label=rapfi&logo=github)](https://github.com/dotb1ue/rapfi/actions/workflows/rapfi.yml)
  [![License](https://img.shields.io/github/license/dotb1ue/rapfi?style=for-the-badge&label=license&color=success)](Copying.txt)
  <br>
  [![Release](https://img.shields.io/github/v/release/dotb1ue/rapfi?style=for-the-badge&label=official%20release)](https://github.com/dotb1ue/rapfi/releases/latest)
  [![Commits](https://img.shields.io/github/commits-since/dotb1ue/rapfi/latest?style=for-the-badge)](https://github.com/dotb1ue/rapfi/commits/master)
</div>

## Overview

Rapfi plays Gomoku and Renju, analyzes positions and compares candidate moves. It runs on the CPU and communicates with a graphical board or match manager through the Piskvork protocol and Yixin extensions.

- Play Freestyle, Standard or Renju.
- Analyze with alpha-beta or Monte Carlo tree search (MCTS).
- Use classical evaluation or an efficiently updatable neural network (NNUE).
- Save evaluations and annotations in a position database.
- Run on x86-64 or ARM64, or try the WebAssembly engine in a browser.

## Getting started

**In a browser**, open [Gomocalc](https://gomocalc.com). No installation is needed.

**On Windows**, the easiest way to start is the Rapfi + YixinBoard package from [Releases](https://github.com/dotb1ue/rapfi/releases/latest). Extract the whole archive, open `Yixin.exe` and start a 15×15 Freestyle game.

**With your own GUI**, download the engine package and select `pbrain-rapfi` (`pbrain-rapfi.exe` on Windows) as a player in a compatible application such as [Piskvork](https://github.com/wind23/piskvork_renju) or [qpiskvork](https://github.com/Joker2770/qpiskvork). Keep `config.toml` and the matching weights with the executable. The engine itself waits for commands when launched in a terminal.

A **Universal** build selects the CPU instruction set automatically. Choose the appropriate OS and architecture. Run `pbrain-rapfi --cpu-info` to check the selected tier. For releases with separate CPU builds, follow the instructions included with that version.

## Documentation

These guides describe the source revision you are reading. For an older package, start with its release notes and bundled guide.

| I want to… | Guide |
| --- | --- |
| Set up a GUI, analyze a position or troubleshoot startup | [User guide](docs/User-Guide.md) |
| Change threads, memory, search mode or neural weights | [Configuration](docs/Configuration.md) |
| Connect a GUI or match manager | [Engine protocol](docs/Protocol.md) |
| Use, back up, convert or read a position database | [Database](docs/Database.md) |
| Build a native, Universal or WebAssembly engine | [Building](docs/Building.md) |
| Work on the engine, run tests or use CI and FishTest | [Contributing](CONTRIBUTING.md) |

## Build from source

With Git, CMake 3.23+, Ninja and Clang installed, run the following from the repository root for a local x86-64 build.

```sh
git submodule update --init Networks
cd Rapfi
cmake --preset x64-clang-Native
cmake --build --preset x64-clang-Native
```

Follow the [runtime setup](docs/Building.md#run-the-engine) to install the configuration and weights. Related projects include the [web GUI](https://github.com/dotb1ue/gomoku-calculator), [training code](https://github.com/dotb1ue/pytorch-nnue-trainer) and [network files](https://github.com/dotb1ue/rapfi-networks).

## Contributing

[Report a bug](https://github.com/dotb1ue/rapfi/issues/new) or read the [contribution guide](CONTRIBUTING.md) before submitting a change.

## License

Rapfi is distributed under the [GNU General Public License version 3](Copying.txt). See [AUTHORS](AUTHORS) for contributors.
