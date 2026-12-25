# Zweriz

[Development roadmap](ROADMAP.md) · [Rust VM compatibility](COMPATIBILITY.md) · [Rebuild from the seed](#rebuild-and-verify)

## Native Windows x64

```powershell
zweriz test.zw
zweriz chess/ui.zw
zweriz build test.zw -o test.exe
.\test.exe
```

The first command compiles to a temporary x64 executable, runs it, removes it
and returns its exit code. Build saves the same native code. Both use the
[Zweriz compiler](native/amd64.zw) and [PE32+ writer](native/pe64.zw).
The installed command needs only Windows. There is no interpreter fallback.
Use trusted input. The compiler exposes low-level memory operations.

### Terminal input, files and strings

The Windows x64 compiler bundles the [text and I/O library](stdlib/everyday.zw)
and [collection helpers](stdlib/collections.zw). Use the rebuilt executable
for these examples. Run this command from a writable directory in the
project and enter an item. Run it again to see the saved list.

```powershell
.\target\amd64\zweriz.exe examples/shopping.zw
```

The [shopping list](examples/shopping.zw) appends to `shopping.txt` in
the working directory. The following example processes comma-separated
words without CSV quoting.

```text
line=input("Tags separated by commas? ")
tags=split(line,",")
for tag in tags {
    print(string.to_lower(string.trim(tag)))
}
```

| Operation | Behavior on Windows x64 |
| --- | --- |
| `io.read()`, `input(prompt)` | Read one line, trimming surrounding ASCII whitespace. Check `io.eof()` for end of input. Redirected input uses UTF-8. |
| `io.read(path)`, `file.read(path)` | Return UTF-8 text. Check `io.ok()` immediately to distinguish a failed read from an empty file. |
| `io.write(path,s)`, `io.append(path,s)` | Replace or append UTF-8 text. Both create a missing file and return a success flag. No newline is added. |
| `io.exists(path)`, `io.delete(path)` | Check for a path or remove an existing file. Return a success flag. |
| `string.len(s)`, `string.find(s,key)`, `string.contains(s,key)` | Byte length, first byte offset or -1, and a case-sensitive presence check. |
| `string.to_lower(s)`, `string.to_upper(s)`, `string.trim(s)` | Windows invariant case mapping and ASCII trimming. String equality compares contents. |
| `string.parse_num(s)` | Parse a trimmed number. Invalid text returns zero and sets `io.ok()` to false. |
| `string.char_code_at(s,i)`, `string.from_char_code(n)` | Zero-based Unicode scalar lookup and construction. NUL is unsupported. |
| `split(s,sep)`, `string.split(s,sep)` | Return a `strings` vector, preserving empty fields. An empty separator leaves the input whole. |
| `string.join(parts,sep)`, `string.replace(s,key,replacement)` | Join strings or replace all non-overlapping matches. |
| `array.push(a,x)`, `array.pop(a)`, `array.concat(a,b)`, `array.shape(a)` | Return new flat arrays or a pair of dimensions. Inputs are unchanged. |
| `math.floor(x)`, `math.ceil(x)`, `math.round(x)`, `math.pow(x,y)` | Numeric functions from the Windows universal C runtime. |
| `os.env(key)`, `os.exit(code)` | Read an environment variable or exit with a status code. |

`file.write`, `file.append` and `file.exists` alias the corresponding
`io` calls. Whole-file reads reject invalid UTF-8, embedded NUL bytes and
files over 4,095 bytes. Appending can create a larger file. Keep dynamic
text within 4,095 UTF-8 bytes and use `scratch` for temporary allocations
in repeated operations. The [compatibility notes](COMPATIBILITY.md) track
the original Rust VM APIs and the current limits.

### Networking

Run `zweriz examples/http.zw` for an interactive GET request. The
[network library](stdlib/network.zw) uses WinHTTP and Winsock directly.

| Call | Result |
| --- | --- |
| `net.http_get(url)` | UTF-8 response body from HTTP or HTTPS |
| `net.http_post(url,body)` | Response body after sending form-encoded text supplied by the caller |
| `net.status()` | Last HTTP response status, or zero if none was received |
| `net.ok()` | Whether the last transfer completed successfully. HTTP errors such as 404 can still have readable bodies. |
| `net.tcp_send("127.0.0.1:9000",text)` | Send text, close the connection and return a success flag |
| `net.tcp_listen("127.0.0.1:9000")` | Wait for one connection, read until the sender closes and return its text |

Use hostnames or IPv4 addresses. The listener blocks until a client
connects. Connected TCP reads and writes have a ten-second timeout.
Received text must fit 4,095 UTF-8 bytes and cannot include NUL. Check
`net.ok()` to distinguish an empty response from failure. The
[loopback tests](native/test-network.ps1) use local HTTP and TCP peers.

### Numerical operations and training

`math.transpose(a)` exchanges rows and columns. `math.trapz(a,dx)`
integrates uniformly spaced samples. `math.gradient(a,dx)` uses central
differences with one-sided endpoints. `math.popcount(x)`, `math.tzcnt(x)`
and `math.lzcnt(x)` count bits in an unsigned 64-bit conversion. Script
numbers are doubles, so not all integers above 2^53 are representable.

`random.float()` samples [0,1). `random.randint(low,high)` includes
both endpoints. `random.uniform(n)` creates an n-by-1 matrix, and
`random.uniform(rows,cols,low,high)` sets the range. The parameters of
`random.normal(rows,cols,mean,sd)` default to 1, 1, 0 and 1.

Run `zweriz examples/train.zw` to fit a slope and intercept. The
[CPU neural library](stdlib/neural.zw) implements ReLU, sigmoid, tanh,
leaky ReLU, GELU, dropout, swish (also SiLU), softplus and softmax.
Softmax normalizes the entire input. Dropout scales surviving elements
by 1/(1-p). The default dropout probability is 0.5 and the default leaky
ReLU slope is 0.01.

```text
w=ones(1,2)
nn.track(w)
nn.zero_grad()
diff=w-3
loss=diff*diff
nn.backward(loss)
print(sum(nn.grad(w)))
nn.step(0.1)
nn.reset()
```

Use two-dimensional matrices for trainable arithmetic. The tape handles
elementwise `+`, `-`, `*`, `/` with a matrix or scalar right operand and
the activations above. Pass the loss array to `nn.backward` directly.
It seeds each element with one and accumulates parameter gradients.
`nn.step(rate)` updates tracked parameters. `nn.zero_grad()` clears
gradients and intermediate records. `nn.reset()` forgets all parameters.
Keep parameters outside the per-iteration `scratch` block and avoid
mutating inputs between forward and backward evaluation. The tape holds
1,023 records, is process-wide and runs on one CPU thread. GPU blocks,
arbitrary indexing and host reductions do not record derivatives.

### System calls and mapped data

- `mmap.load_f64(path)` copies complete little-endian doubles from a
  read-only mapping into a vector. Trailing partial doubles are ignored.
  The file limit is 4,000,000 bytes and the result must fit the script
  arena. Check `io.ok()` for errors.
- `os.cmd(command)` runs a trusted Windows shell command and captures
  up to 4,095 bytes of standard output. Check `io.ok()` for failure.
  Do not interpolate untrusted input into shell commands.
- `ffi.load("ucrtbase.dll")` returns a numeric handle or zero. For example,
  `ffi.call(handle,"pow",2,5)` returns 32. Use only trusted functions that
  take zero to four doubles and return a double. Calling the wrong signature
  can crash the process. Handles last until process exit, up to 128 loads.

### Check, run and test

Use the compiler built by `bootstrap64.ps1` to try the new commands.

```powershell
.\target\amd64\zweriz.exe check chess/gpu.zw
.\target\amd64\zweriz.exe run examples/plain.zw
.\target\amd64\zweriz.exe test benchmarks/gpu-tests.zw
```

`check` compiles and resolves calls in memory without creating an executable
or running the program. `run` is the explicit form of direct execution.
Compiler diagnostics include the source file, line and column for parser
errors, unknown variables, unresolved functions and incorrect argument counts.

`test` executes the script's top-level code, then calls its zero-argument
`test_` functions in declaration order. Imported helpers are excluded from
discovery. An empty suite, a test with parameters or a failed assertion
returns a nonzero status. A failed assertion reports its source line and
stops the run. All three commands accept `--release` and `--no-opt`.

```text
fn test_sum() {
    assert(sum([1,2,3])==6)
}
```

### Inspect native expressions

Run `zweriz ir benchmarks/speed.zw` to inspect the typed expressions used
by the Windows backend without executing the program. Use `--no-opt` to
see the original operations before constant folding. Each source location
starts a new expression and resets the value numbers. Local numbers refer
to slots in the current function.

The [IR builder and emitter](native/ir.zw) handle numeric and Boolean
literals, local loads, arithmetic, comparisons, checked subscripts, known
direct calls, short-circuit evaluation and branches for `if` and `while`.
Call operands are evaluated left to right. `and_then` and `or_else` skip
the right operand when the left operand determines the result.

The listing covers expressions that use this path. Closures, interpolation,
foreign calls, property access, slices and other specialized operations
can still use the direct emitter. The freestanding compiler and OpenCL
kernel compiler keep their separate representations.

The compiler infers a return type from consistent explicit returns.
Ordinary assignments preserve explicit local annotations. Direct calls
to previously declared script functions check known argument types, and
annotated functions check explicit returns. Mixed returns and unannotated
parameters can leave a type unknown. These checks do not establish that
every control-flow path returns.

For performance experiments, disable individual passes with
`--no-regalloc`, `--no-inline`, `--no-fold`, `--no-load-fusion`,
`--no-unroll`, `--no-simd` or `--no-dce`. The
[pass benchmark](benchmarks/measure-passes.ps1) checks output and compares
each workload with its normal release build.

### Plain syntax

Run `zweriz examples/plain.zw` to try the [score example](examples/plain.zw).
The Windows x64 compiler accepts both styles in the same file.

```text
let score be 0
repeat 3 times
    set score to score + 10
end

if score is at least 30 then
    say f"You won with {score} points!"
else
    say "Try again."
end
```

| Plain form | Existing form |
| --- | --- |
| `let score be 0` | `score = 0` |
| `set score to 10` | `score = 10` (requires an existing local with `set`) |
| `say score` | `print(score)` |
| `if ready then … else … end` | `if ready { … } else { … }` |
| `while ready do … end` | `while ready { … }` |
| `for each item in items do … end` | `for item in items { … }` |
| `function double(x) do return x * 2 end` | `fn double(x) { return x * 2 }` |

Use `is` and `is not` for `==` and `!=`. Numeric comparisons also accept
`is less than`, `is greater than`, `is at most` and `is at least`.
`repeat count times … end` reads the count once, drops any fractional
part and skips the body for zero or negative counts. Indentation is
optional. Close each word-based block with its own `end`.
Keep parentheses for ordinary calls such as `double(5)`. Use `say value`
without parentheses because `say(value)` calls a function named `say`.
GPU blocks and the x86 bootstrap dialect retain their existing grammar.

### Rebuild and verify

From PowerShell 7 on Windows with x86 application support, run

```powershell
.\bootstrap64.ps1
.\native\test-windows.ps1 -Executable .\target\amd64\zweriz.exe
.\native\test-pe.ps1 -Executable .\target\amd64\zweriz.exe
.\native\test-chess.ps1 -Executable .\target\amd64\zweriz.exe
.\native\test-optimize.ps1 -Executable .\target\amd64\zweriz.exe
.\native\test-ir.ps1 -Executable .\target\amd64\zweriz.exe
.\native\test-everyday.ps1 -Executable .\target\amd64\zweriz.exe
.\native\test-library.ps1 -Executable .\target\amd64\zweriz.exe
.\native\test-network.ps1 -Executable .\target\amd64\zweriz.exe
.\native\test-ffi.ps1 -Executable .\target\amd64\zweriz.exe
.\native\test-plain.ps1 -Executable .\target\amd64\zweriz.exe
```

[bootstrap64.ps1](bootstrap64.ps1) checks the x86 seed, packages the Zweriz
sources into target/amd64/compiler.zw and uses the seed to build an x86
cross-compiler. That compiler produces stage1.exe. Stage 1 builds stage 2,
which builds zweriz.exe. All three x64 files must be byte-identical.
The script leaves the installed command unchanged. To check an installation
against the same sources, run

```powershell
zweriz build target/amd64/compiler.zw -o target/amd64/rebuilt.exe
Get-FileHash (Get-Command zweriz.exe).Source, .\target\amd64\rebuilt.exe
```

The compiler source uses the #word32 integer dialect. Ordinary scripts use
the [script compiler](native/program.zw) and [runtime](native/values.zw).
The Windows tests cover floating-point operations, arrays, closures, classes,
exceptions, threads, imports and error handling. Full language compatibility
remains open.

### Native optimization

Both `zweriz file.zw` and `zweriz build file.zw` enable the
[x64 optimizer](native/optimize.zw) by default. `--release` explicitly selects
the same mode. For comparison, `zweriz build file.zw --no-opt` produces a
native baseline with these passes disabled.

The optimizer folds exact small integer expressions, removes unreachable
statements without outstanding fixups, and inlines simple unary functions
with one literal arithmetic operand. Eligible constant-bound loops keep a
set of up to six numeric locals and literal operands in XMM registers.
Loops with a local start or limit reserve two of those registers for
the counter and captured limit. Up to four remain for the loop body.
Several dependent updates can share those registers within a loop.
Array initialization uses SSE2 pair stores. The unrolled sum keeps the
original floating-point addition order.

Run `.\benchmarks\measure.ps1` for native comparisons. Supply `-References`
with a directory containing the matching external speed.c and speed.rs
benchmarks to include GCC and Rust. Results go to target/timings.
See [measurements and methodology](ROADMAP.md#self-hosted-x64-measurements).

### Native DLL calls on Windows x64

Declare the exact exported name and signature before calling it.
Run [examples/ffi.zw](examples/ffi.zw) for a complete example.

```text
extern "kernel32.dll" GetCurrentProcessId() -> u32
extern "kernel32.dll" GetSystemTimeAsFileTime(ptr) -> void

print(GetCurrentProcessId())
stamp=mem.alloc(8)
GetSystemTimeAsFileTime(ffi.ptr(stamp))
print(mem.load32(stamp,4))
```

The [binding code](native/ffi.zw) emits a Win64 call stub and resolves
the function on first use. DLLs are loaded by basename from the generated
executable's directory or System32. For your own trusted DLL, build a
standalone executable and put the DLL beside it. A direct script run
uses a temporary executable directory. DLLs stay loaded for the process.

- Fixed signatures support up to 16 parameters of type `i32`, `u32`,
  `isize`, `f64` or `ptr`. Results also support `void`. Match the actual
  export exactly. A bad declaration or invalid pointer can crash the app.
- `ffi.ptr(buffer)` takes the address of a byte buffer. `ffi.ptr(0)`
  produces a null pointer. `ffi.number(p)` converts a pointer to a double.
  Use `ptr` with `mem.storePtr` and `mem.loadPtr` for full-width values.
  Script numbers preserve integers exactly only through 2^53.
- `ffi.utf8(text)` creates a null-terminated byte buffer.
  `ffi.string(buffer)` reads a terminated UTF-8 buffer up to 4,095 bytes.
- `mem.static(64)` reserves one zero-initialized 64-byte buffer per call
  site for the lifetime of the process. Avoid retaining pointers into
  scratch storage after its block ends.
- `ffi.callback(fnName)` wraps a previously defined top-level function
  with zero to four `ptr` parameters and a `ptr` result. Use synchronous
  callbacks on the calling thread. The library's `guiProc` demonstrates
  this for a Windows message handler.

The current ABI subset excludes variadic calls, structures passed by
value and floating-point callbacks. Use byte buffers for structures
passed by address.

### Native Windows GUI

[stdlib/gui.zw](stdlib/gui.zw) contains the ordinary Zweriz window
procedure, control creation, Unicode conversions and event loop.
The bootstrap bundles this source for automatic use. To customize it,
copy it beside your program as `gui.zw` and put `import gui` first.
Changes then apply when you compile your program. No compiler rebuild
is required. The same naming convention works in other local modules.
For example, `import tools` exposes `fn tools_double(x)` as `tools.double(x)`.
The `subsystem windows` directive selects the GUI executable subsystem.

Run the [interactive example](examples/window.zw) with
`zweriz examples/window.zw`. Build a standalone desktop app with
`zweriz build examples/window.zw -o hello.exe`. Programs using
`gui` target the Windows GUI subsystem and use the system's User32
and GDI32 libraries. Console-only programs retain their console.

```text
gui.window("My app",360,150)
gui.heading("Hello, Windows",20,15,320,42)
done=gui.button("Done",20,80,100,34)
while true {
    event=gui.next()
    if event==0 { break }
    if event==done { gui.close() break }
}
```

Create one window on the main thread. Set up controls before the first
call to `gui.next()`. Each control returns a numeric handle. Positions
are fixed client coordinates in logical pixels. Tab navigates controls.

| Call | Behavior |
| --- | --- |
| `gui.window(title,width,height)` | Create a window with the requested client size |
| `gui.heading(text,x,y,w,h)`, `gui.label(text,x,y,w,h)` | Show a heading or label |
| `gui.input(text,x,y,w,h)`, `gui.button(text,x,y,w,h)` | Create a single-line edit or push button |
| `gui.next()` | Show the window and block until a button click or closure. Returns the clicked handle or zero on closure |
| `gui.text(control)` | Read a control's Unicode text into an arena string |
| `gui.setText(control,text)`, `gui.title(text)` | Change a control's text or the window title |
| `gui.enable(control,flag)`, `gui.focus(control)` | Change enabled state or keyboard focus |
| `gui.close()` | Destroy the window. Exit your event loop after this call |

Keep dynamic strings within 4,095 UTF-8 bytes. Wrap temporary text work
in `scratch` as in the example. Long-running work on the event thread
blocks window updates. Run `.\native\test-gui.ps1` from an interactive
Windows desktop to test the controls and both close paths.

### GPU blocks

Write ordinary numeric functions. The compiler generates SPIR-V and host
dispatch code when a GPU block calls them. For example, this function
runs independently for each element.

```text
fn steps(n) {
    count=0
    while n>1 {
        if n%2==0 { n=n/2 }
        else { n=n*3+1 }
        count+=1
    }
    return count
}

input=[1,2,3,4,5]
GPU { counts=steps(input) }
print(sum(counts))
```

This prints 15. The same function can run on a scalar on the CPU.
[control.zw](benchmarks/control.zw) compares the two and shows how to
return an array from a GPU block inside a function.

The [device compiler](native/compute.zw) chooses a dispatch strategy.

- Array expressions call scalar helpers in parallel. Each assignment
  becomes one kernel with its arithmetic fused. Vector inputs must have
  the same shape. A single expression can capture up to 16 inputs.
- A single loop of the form `for i=0 to len(a) { b[i]=a[i]*2+i }`
  can run in parallel when all accesses use the same index. The host
  checks the participating lengths before dispatch.
- The optimized compiler also flattens two rectangular zero-based loops
  with one store and matching `[row,col]` accesses. Each work item owns
  one cell. Positive integer extents may be constants or scalar locals.
  Shifted subscripts, additional statements and unsupported bounds keep
  the ordered path. `--no-opt` disables automatic loop parallelization.
- Explicit control flow, indexed functions and dependent updates use
  one GPU work item to preserve order. For example, this computes
  running totals with a data dependency between iterations.

```text
a=[2,4,6]
GPU {
    out=zeros(len(a))
    for i=0 to len(a) {
        out[i]=a[i]
        if i>0 { out[i]+=out[i-1] }
    }
}
print(out[2])
```

This prints 12. Numeric code supports mutable locals, comparisons,
short-circuit logic, arithmetic, if/else, while, counted for loops,
break, continue, return, one- and two-dimensional indexing, len and
earlier numeric helpers. Use explicit `: array`, `: matrix` or `: f64`
annotations to disambiguate parameters. Preallocate arrays or start a
block with zeros, ones or literal array assignments. The host prepares
these allocations. Use one host thread for ordered kernels because they
share a transfer area.

Device arithmetic uses float32, including array transfers and counters.
Keep integer computations within the exact range of float32. Device
memory, driver timeouts and compiler limits still apply. Direct recursion,
dynamic allocation in loops, objects, strings, I/O and arbitrary host
library calls are unsupported. Avoid infinite loops on the display GPU.

Plain GPU blocks support reductions over named inputs.

```text
a=ones(3,5)
b=ones(3,5)
GPU {
    for r=0 to 3 {
        for c=0 to 5 { a[r,c]=r*5+c }
    }
}
GPU { s=sum(a) d=dot(a,b) lo=min(a) hi=max(a) rows=row_sum(a) }
print(s)
print(rows[2])
```

This prints 105 and 60. The four scalar reductions use up to 512 parallel
partial results followed by one combining work item. Only the final float
is read back. `row_sum` uses one work item per row and returns a vector.
`dot` requires matching shapes. Empty sums and dot products return zero.
Empty minima and maxima raise an array error. Float32 rounding and the
order of addition can change low bits compared with a CPU sum.

The [runtime](native/devices.zw) defaults to the first GPU on the first OpenCL
platform. Call `gpu.platforms()` and `gpu.devices(platform)` for counts.
Call `gpu.select(platform,device)` once before querying `gpu.name()` or
dispatching work. Indices are zero-based, with up to 128 entries available
per list. The selected device needs a 64-bit driver supporting OpenCL SPIR-V via
clCreateProgramWithIL. The process keeps one context, an in-order queue,
a cache of compiled kernels keyed by exact SPIR-V, and a device buffer
that grows in 64 KiB increments. Normal exit releases them. A new process
starts cold.

Consecutive plain GPU maps can share one upload and one readback. The
compiler groups maps that read earlier results or share an input array.
Each named result remains available to the CPU after the group finishes.
For example, these three kernels produce three arrays in one round trip.

```text
a=[1,2,3]
GPU { b=a+1; c=a*2 }
GPU { d=b+c }
print(sum(b))
print(sum(c))
print(sum(d))
```

Arrays in a group must have the same length and column count. The runtime
interleaves inputs and results in a shared buffer. The compiler splits
groups to fit the 3 MiB staging area, with at most 16 distinct packed
locals and 100 maps per multi-result group. A separate fast path handles
repeated updates to one result using literals or numeric helpers.

The compiler can keep arrays on the device across independent numeric
assignments. In this example the CPU sums a separate array between kernel
submissions. Both GPU results come back together.

```text
a=[1,2,3]
other=[10,20]
GPU { b=a+1 }
total=sum(other)
total+=2
GPU { c=b*2 }
print(total)
print(sum(c))
```

The compiler checks scalar arithmetic, `sum` and `len` on known arrays,
and reads of the dispatch and transfer counters. It flushes the queue
before running the CPU statements. Empty maps still run the CPU work.
Reading a pending output, writing an array, or computing a scalar needed
by the next kernel ends the group. Calls outside this subset, control
flow, unrelated maps, ordered code, `gpu.wait()`, and changes to automatic
or asynchronous dispatch also end the group. The runtime reads back all
outputs together. Reassigning an array leaves existing aliases pointing
to the original data. Later groups see CPU edits.

Plain `GPU` requests GPU execution and waits for completion. Driver errors
stop execution. For element-wise array expressions there are two options.

```text
a=[1,2,3,4]
GPU auto { b=a*2+1 }
GPU async { squares=a*a }
total=sum(b)
gpu.wait()
print(total+sum(squares))
```

- `GPU auto` selects native CPU code below 8,192 elements for an unbuilt
  kernel or below 256 for a cached one. Larger maps use the GPU. This
  size heuristic does not predict the work inside a helper. CPU doubles
  and GPU floats may round differently. Choose plain `GPU` for fixed placement.
- `GPU async` submits a single named result and flushes the queue. Run
  independent CPU work and call `gpu.wait()` in the same scope before
  reading or replacing that result. The compiler rejects premature
  reads and inserts a wait at normal scope exit. Only one outstanding
  result is supported per scope. The wait drains the shared queue.

Use `gpu.contexts()`, `gpu.builds()`, `gpu.allocations()`, `gpu.dispatches()`
and `gpu.cpu_maps()` to inspect counts within the current process.
`gpu.uploads()` and `gpu.downloads()` count buffer transfers, including
asynchronous transfers at submission time.
`gpu.work_items()` counts submitted work items across all dispatches.

```powershell
zweriz benchmarks/control.zw
zweriz benchmarks/gpu.zw
.\native\test-devices.ps1 -GPU
```

The hardware tests check 65,537 arithmetic results, 1,024 data-dependent
loops, a running total, a two-counter machine, multidimensional indexing,
short-circuit behavior and bounds checks. Omit `-GPU` for host-only tests.

### Byte buffers

```text
b=mem.alloc(5)
mem.store8(b,0,255)
mem.store32(b,1,305419896)
print(mem.size(b))
print(mem.load32(b,1))
```

Buffers are zero-initialized. Offsets are in bytes and 32-bit accesses
are little-endian, including unaligned accesses. Loads and stores check
the full range. Stores require an unsigned integer of the requested width.
Use `: buffer` for function parameters. Buffers follow the arena lifetime
rules described below.

### Matrices and chess

The [chess example](chess/ui.zw) plays up to 200 half-moves using a
[one-ply CPU search](chess/search.zw). It uses the complete board state.
Run `zweriz chess/perft.zw` to check opening
move counts at depths one through three (20, 400, 8902).

Run `zweriz chess/gpu.zw` for the [GPU-assisted one-ply search](chess/gpu_search.zw).
The CPU generates legal moves and applies them to board copies. The GPU
evaluates squares, sums each candidate's row and finds the maximum score.
The CPU selects the first tied move. `zweriz chess/compare.zw` compares
each score and each chosen move with CPU search across 200 plies.
The separate [positional evaluator](chess/heuristics.zw) maps material
and position weights across a batch of boards and sums the scores by row.
Run `zweriz test chess/heuristics_tests.zw` to check both sides and partial batches.

```text
a = zeros(2,3)
a[0,1] = 4
b = math.shift2d(a,1,1)
print(b[1,2])
print(sum(blend(b == 4, ones(2,3), zeros(2,3))))
```

Matrices use row-major storage. The column count must be positive.
Matrix arithmetic and comparisons require a matrix on the left and a
scalar or same-shaped matrix on the right. The compiler tracks matrix
types for local expressions and accepts explicit matrix parameter and
return annotations. Optimized matrix arithmetic processes two doubles per
SSE2 instruction and handles odd-length tails separately.
Slices such as `a[1:3]` copy a flat range with an exclusive upper bound.

A `scratch { ... }` block reclaims allocations on normal exit. Keep
references to its temporary arrays, objects and strings inside the block.
The compiler does not check escaping references. Use this feature only
in single-threaded code because the arena is shared.

## Freestanding x86 and Windows PE32

Run `zweriz --x86` to emit the freestanding compiler as x86.elf, or
`zweriz --x86 native/demo.zw demo.elf` to build a program.

Run from PowerShell 7 on Windows with x86 application support.

```powershell
.\bootstrap.ps1
.\target\zw32\program.exe
```

The [seed](bootstrap/zw32.exe) is a 23,040-byte Windows x86 executable.
It imports only KERNEL32.dll. PowerShell supplies the input, saves the
compiler's binary output, compares two generations and checks the demo.
The compiler emits both PE32 and Multiboot ELF32 directly. This path
needs no external compiler, linker, interpreter, emulator or package install.

| Generated file under `target/zw32` | Purpose |
| --- | --- |
| `stage1.exe` | Compiler built by the seed |
| `zw32.exe` | Same compiler rebuilt by stage 1 |
| `compiler.elf` | Freestanding compiler with debug-port I/O |
| `program.exe` | Windows build of the input file |
| `program.elf` | Freestanding build of the same input |

To compile another program, run `.\bootstrap.ps1 -Source .\native\demo.zw`.
The script only runs the generated program automatically for the default demo.
The ELF checks validate headers and length. Execution on hardware is a
separate test. Use trusted sources because the raw memory primitives are unchecked.

### Source and seed

[bootstrap.ps1](bootstrap.ps1) assembles the source from the scanner prefix of
[native/compiler.zw](native/compiler.zw), the [PE writer](native/pe32.zw)
and the [x86 code generator](native/x86.zw). Only the scanner before
`fn copy_token()` is used. The historical C output routines in that Zweriz
file are inactive. The compiler reads bytes from stdin and writes an image
to stdout. Prefix the [prelude](native/prelude.zw) and program with a single
`!` for Windows output. Omit the marker for ELF. The freestanding target uses
port 0xe8 for input and 0xe9 for output.

The seed's SHA-256 is
`5ED21E06B6D090455D7BBA41B32751AAFCD6F0E977A565F518F930E4559B08BF`.
A matching rebuild demonstrates reproducibility from this seed. The initial
transition used the earlier Windows compiler to generate x86 code.

### Language scope

The self-hosted target supports signed 32-bit integer arithmetic, named
functions before top-level statements, recursion, conditionals, loops,
one-dimensional integer arrays, literal strings and printing. Source
including the prelude must fit within 198,975 bytes. Arrays use a bump
allocator and live until exit.

See [ROADMAP.md](ROADMAP.md) for priorities.
