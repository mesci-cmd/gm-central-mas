# Third-party code

This directory intentionally does not contain vendored benchmark or model
repositories.

## G-Memory

The memory adapter calls the official implementation:

- Repository: <https://github.com/bingreeky/GMemory>
- Pinned commit: `7b581c51d993bd600df14691d101d7e601040cc6`

Install it with:

```bash
./scripts/setup_gmemory.sh
```

or set `GMEMORY_ROOT` to an existing checkout of that commit.

The project-owned compatibility layer is located in
`integration/gmemory_integration/`.

## Benchmarks

AppWorld and ALFWorld are external dependencies. Install their official
distributions and comply with their licenses when using task data or simulator
assets.
