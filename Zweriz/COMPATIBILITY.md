# Rust VM and self-hosted Windows x64 compatibility

The [original compiler registry](https://github.com/Toiabzahoor/Zweriz/blob/d25f763cfb926e097fe5589389fcb0de66dd4375/Zweriz/src/compiler.rs#L55-L87)
contains 62 names. Some are aliases, including `nn.silu` and `nn.swish`.
Registration alone does not establish complete behavior. This inventory
compares those names with the current Windows build and its tests.

## Restored in the Windows library

| Module | Original names now available |
| --- | --- |
| io | read, write, append, exists, delete |
| string | len, parse_num, to_lower, to_upper, contains, char_code_at, from_char_code |
| array | shape, push, pop, concat |
| math | floor, ceil, round, pow |
| os | env, exit |

These 22 names are exercised by [test-everyday.ps1](native/test-everyday.ps1).
The [original core runtime](https://github.com/Toiabzahoor/Zweriz/blob/d25f763cfb926e097fe5589389fcb0de66dd4375/Zweriz/src/modules/core.rs)
used Rust strings and returned errors to the VM. The Windows version uses
bounded UTF-8 strings, status flags and flat vectors. Input trimming, case
mapping and numeric parsing can differ. The copy-producing array helpers
do not preserve matrix dimensions. See the [API notes](README.md#terminal-input-files-and-strings).

## Existing Windows operations

`time.sleep`, `time.now`, `array.clone`, `math.shift2d`, `math.min` and
`math.max` already existed. Treat `time.now()` as an elapsed-time clock
on Windows. Rust returned Unix time.

## Additional Windows implementations

The following 32 names bring coverage to 60 of the 62 registered names.
This counts entry points, including aliases. Behavior and platform support
still differ from the original VM. The [library tests](native/test-library.ps1)
and [loopback tests](native/test-network.ps1) exercise these implementations.

| Original names | Windows status |
| --- | --- |
| random.float, uniform, randint, normal | Windows random source, double-precision sampling and Box–Muller normal samples |
| mmap.load_f64, os.cmd | Read-only mapping copied to an array, Windows command interpreter instead of Unix sh |
| math.transpose, trapz, gradient, popcount, tzcnt, lzcnt | CPU implementations in [collections.zw](stdlib/collections.zw) |
| net.http_get, http_post, tcp_send, tcp_listen | [WinHTTP and IPv4 Winsock](stdlib/network.zw) replace the [original curl and TCP implementation](https://github.com/Toiabzahoor/Zweriz/blob/d25f763cfb926e097fe5589389fcb0de66dd4375/Zweriz/src/modules/net.rs). Text size limits apply. |
| nn.relu, sigmoid, softmax, track, backward, step, zero_grad, tanh, leaky_relu, gelu, dropout, swish, silu, softplus | [CPU training and activations](stdlib/neural.zw). The [original VM](https://github.com/Toiabzahoor/Zweriz/blob/d25f763cfb926e097fe5589389fcb0de66dd4375/Zweriz/src/vm.rs#L213) also had GPU backward paths. |
| ffi.load, ffi.call | Fixed numeric signatures with up to four f64 arguments, plus the existing typed extern interface |

## Remaining original entry points

`chess_batch_generate` and the original seven-argument `search` have no
direct replacement. The current [chess engine](chess/engine.zw) takes board
state and a legal move list for one-ply evaluation. The former search
accepted depth and pruning parameters.
