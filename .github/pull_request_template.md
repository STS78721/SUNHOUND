## Problem

<!-- What is wrong or missing, and how it shows (log line, scene, issue number). -->

## Change

<!-- What this pull request changes, and why this way. One topic per pull request. -->

## How it was tested

<!-- OS (Windows / Linux / Steam Deck), GPU and driver, which mission/scene, how long, fresh profile or not. -->

## Checklist

- [ ] `python tools/check_content.py --staged` passes, and nothing from the game is in this pull request (no game
      files, generated C, shaders, shader caches, or builds).
- [ ] Changes keep clean Zero-Config defaults and do not bundle personal INI files or developer paths.
- [ ] Copied third-party code keeps its license header and has an entry in `THIRD_PARTY_NOTICES.md`.
- [ ] Generated C is not edited by hand.
