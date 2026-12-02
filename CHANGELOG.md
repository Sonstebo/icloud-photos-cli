# Changelog

## Unreleased

- `refresh` indexes at most 2000 images a pass (`--index-limit`, `0` for no
  bound), so an hourly pass always reaches the GUI export and a first library
  is worked off a slice at a time; its index step may use the GPU like `index`.
- `lap-export` writes thumbnails as files in the app's thumbnail cache, the
  database row holding only their key, and skips unchanged ones. Thumbnail
  blobs left by earlier exports are moved out on the next export. Browsing
  no longer waits on a database write per tile, and the library database
  shrinks by the size of its thumbnails (11 GB to 1.8 GB here) after a VACUUM.
- The timer starts its first pass five minutes after the user manager starts
  (`OnStartupSec`), not after boot, which a later login had already passed.
- The systemd unit runs on mains power only, is capped at four cores, bounds
  memory as a share of the machine's, and is the first thing the kernel kills.

## 0.2.0 (2026-09-08)

First public release, https://github.com/Sonstebo/icloud-photos-cli.

- Catalogue of the whole library from the CloudKit change feed (assets, albums,
  people, face crops), incremental sync, hourly systemd timer.
- Bounded preview and original cache with pinning and eviction.
- `search` by text, date, kind, favourite, album, collection, location, Live
  Photo, `--semantic` (CLIP ViT-B/32) and `--similar`; `--person` from faces
  matched to iCloud's named people; `faces` review commands; collections.
- `index` in a resumable background worker; `compute auto|cpu|gpu`, the GPU
  through onnxruntime-ggml with a self-test and CPU fallback; queries stay on
  the CPU.
- `lap-export` and `lap-fetch` for browsing the library in lap.
- Every command has `--json`; errors are one line with a code and a non-zero
  exit; nothing writes to iCloud.
