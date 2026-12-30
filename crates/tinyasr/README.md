# tinyasr (vendored)

A copy of the [TinyASR](https://github.com/dkaraush/tinyasr) engine at commit
[`c2e03f2`](https://github.com/dkaraush/tinyasr/commit/c2e03f26442ab2e4b9e14c3919a85eede2f86d84)
with [`patches/tinyasr-engine-v2.patch`](../../patches/tinyasr-engine-v2.patch) applied.
Only `src/` and `include/` are kept; models, the web demo and benchmarks stay upstream.

Modified files: `include/tinyasr.h`, `src/context.rs`, `src/ffi.rs`, `src/file.rs`,
`src/kernels.rs`, `src/model.rs`, `src/session.rs`.

To rebuild this directory from a fresh upstream checkout:

```sh
git clone https://github.com/dkaraush/tinyasr && cd tinyasr
git checkout c2e03f26442ab2e4b9e14c3919a85eede2f86d84
patch -p1 < /path/to/tinyasr-server/patches/tinyasr-engine-v2.patch
```

Licensed under Apache-2.0, same as upstream. See [LICENSE](LICENSE).
