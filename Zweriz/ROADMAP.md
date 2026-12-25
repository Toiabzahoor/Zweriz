# Zweriz roadmap

**The finish line is a month of real work in Zweriz, including maintaining
Zweriz itself.** Start with a clean machine. Install the compiler, automate
tasks, build and debug applications, ship updates, fix a compiler bug and
rebuild the toolchain offline. Every step should be possible with Zweriz
source, documented system facilities and a published bootstrap seed.

Today the Windows compiler rebuilds itself and runs native programs.
[bootstrap64.ps1](bootstrap64.ps1) still assembles the compiler sources
and drives the stages. The test and benchmark harnesses use PowerShell.
The script runtime limits ordinary dynamic text to 4,095 UTF-8 bytes.
These are concrete dependencies and limits to remove.

## What counts as replacing another language?

Keep a single-file path, `zweriz file.zw`, even when projects and packages
arrive. For each row, take a real task previously done elsewhere, save
representative inputs and expected results, and maintain its replacement
through at least one change request. All rows below remain open.

| Workflow | Replacement to keep using | Evidence of completion |
| --- | --- | --- |
| Shell and PowerShell automation | Back up a project, run its tests and produce a release archive | Handle paths with spaces, failed children, cancellation and restore. Run without a shell script. |
| Python utilities and data analysis | Import CSV and JSON logs, clean records, group by date and plot a report | Stream input larger than RAM, reconcile totals with a reference and report bad rows by location. |
| JavaScript or TypeScript services | Publish a versioned HTTP API and serve a browser client | Exercise authentication, migrations, concurrent clients and rollback. Track browser-side dependencies separately. |
| C# or Java desktop software | Maintain a searchable local notes app | Install on a second machine, edit with Unicode input, recover unsaved work and upgrade without losing data. |
| C or Rust native development | Build a binary file indexer and a library callable through the C ABI | Check layout, malformed input, peak memory, cancellation and calls from an independent test client. |
| Game development | Ship a playable 2D game with keyboard input, audio, saves and settings | Verify stable timing, resize, pause, device loss and save compatibility across releases. |
| Numerical and GPU work | Train a model, save it and resume training. Run the chess workload. | Compare CPU and device values, memory use and elapsed time. Run CPU-only on a machine without OpenCL. |
| Language development | Change syntax, update the formatter, add a diagnostic and ship a compiler release | Build, test, document, package and roll back using Zweriz tools offline. |

**Track independence at three levels.**

1. **Application independence.** A user runs the distributed program
   without installing Zweriz, a second language runtime or a developer SDK.
   List required OS versions, libraries and drivers with each artifact.
2. **Development independence.** A developer can edit, build, test, debug,
   profile and distribute a project with the Zweriz distribution. No task
   requires writing glue in another language or contacting a hosted service.
3. **Toolchain independence.** A maintainer can recover the compiler and
   tools from a verified seed, sources and local dependencies. Publish
   exactly which executables and system APIs are trusted at each stage.

Use four labels in the release report for dependencies — **Zweriz source**,
**host OS or driver**, **bundled native library**, and **external tool**.
For example, WinHTTP belongs to Windows, OpenCL needs a driver and SQLite
would be a native dependency. List versions, licenses and offline sources.
A wrapper still carries the dependency it calls. Keep optional integrations
out of the core build and provide a tested path without them. Prefer maintained
system security libraries for TLS and certificate validation.

## Delivery order

**First release goal — build a file search tool in ordinary Zweriz.** A user
can search a directory tree, filter by extension, read a JSON configuration,
print matching lines with filenames and line numbers, and save a report.
The same source must work from the command line and as a standalone Windows
executable. The application should need no PowerShell wrapper or hand-written
Win32 calls. This is the first milestone because it exercises input, storage,
errors, collections and packaging together.

Start with A and the compatibility tests in D. Build the search tool as each
API lands. After B, use the new file and process APIs to start replacing the
PowerShell build in I. After C, use E and J on every new project. Develop
F, G, H and K against actual applications. L closes the roadmap.
The numbered sections below the milestones track implementation details
and measurements. New commands and API names are proposals until tested.

| Milestone | Depends on | Evidence required to close |
| --- | --- | --- |
| A. Reliable program input and output | Current x64 compiler | A built program copies a large file and reports failures accurately |
| B. Files and structured data | A | A directory inventory round-trips through JSON |
| C. First CLI release | A, B | A clean checkout builds and runs the search tool against a fixture tree |
| D. Language compatibility | Start alongside A | Core scripts and legacy interfaces have behavior tests and documented differences |
| E. Projects and distribution | C, module rules from D | Two clean machines build the same locked project |
| F. Services and desktop apps | B, cleanup rules from D | A persistent service and desktop client survive failures and restarts |
| G. Systems and portability | D, typed IR and memory rules | Each advertised target builds and runs its own conformance tests |
| H. Accelerated workloads | Existing CPU reference tests | Hardware runs match reference results, with transfer costs reported |
| I. Independent toolchain | A, B, then E for distribution | Offline recovery builds the compiler and tools without a development shell |
| J. Daily development | D, E | Diagnose and ship a change to a multi-package project with Zweriz tools |
| K. Application coverage | B, E, F and the relevant parts of G and H | Every workflow above has a maintained application and a dependency inventory |
| L. Daily-use release | A–K | Complete the adoption trial, clean-machine audit and recovery drill |

### A. Reliable program input and output

- [ ] Add application arguments to the [driver](native/cli.zw) and runtime.
  Separate compiler flags with `--`. Specify the executable name separately
  from user arguments. Test empty arguments, spaces, quotes, trailing
  backslashes, non-ASCII paths and literal flags in both execution modes.
- [ ] Add standard error and redirected stdin/stdout to the
  [everyday library](stdlib/everyday.zw). Distinguish EOF, an empty line and
  an error. Test a pipeline with redirected output and an early reader exit.
- [ ] Introduce binary open, read, write, seek, flush and close over checked
  buffers. Return actual byte counts. Handle partial operations and keep the
  original error when cleanup also fails. Test embedded zeroes and empty files.
- [ ] Replace fixed-size text assumptions in [values.zw](native/values.zw)
  and library calls. Define byte length versus scalar length, allocation
  limits, ownership and lifetime across scratch scopes. Decode UTF-8 across
  chunk boundaries. Preserve the existing short-string API during migration.
- [ ] Provide catchable errors with operation, path and OS code. Keep
  `io.ok()` available for existing programs. Cover missing files, denied
  access, invalid UTF-8, closed handles and failed writes.

**Exit test.** Copy a 16 MiB binary fixture byte for byte using a 64 KiB
buffer. Read lines of 4,094, 4,095, 4,096 and 65,537 bytes, including CRLF,
split multibyte characters and a final line without a newline. Repeat a
failed open and a successful close 1,000 times and check handle counts.

### B. Files and structured data

- [ ] Implement path join, split, extension, normalization, absolute paths,
  working and temporary directories. Cover drive roots, UNC paths, spaces,
  Unicode and parent segments. Document symbolic link behavior.
- [ ] Add file metadata, directory iteration, recursive creation, copy,
  rename, replace and removal. Skip directory links by default during
  recursion. Test a cycle, a disappearing entry and an unwritable destination.
- [ ] Add growable lists, dictionary key/value iteration, membership,
  sorting with a comparator, joining and substring search. Specify ordering,
  mutation during iteration, aliasing and the cost of repeated append.
- [ ] Implement JSON parsing and encoding with arrays, objects, booleans,
  numbers, strings and null. Define duplicate-key and numeric range rules.
  Test escapes, surrogate pairs, invalid numbers, trailing data and nesting
  limits. Return source locations for malformed input.
- [ ] Expose a wall clock separately from monotonic timing. Add UTC formatting,
  file timestamps and child processes with argument vectors, separate output
  streams, exit status and timeouts. Keep shell evaluation explicit.

**Exit test.** Inventory a nested directory, sort relative paths, encode
sizes and modification times, then reload the report in another process.
Validate against a known fixture, including empty and Unicode filenames
where supported. A failed replacement must preserve the previous report.

### C. Ship the command-line application

- [ ] Add `examples/find.zw`, a sample config and a deterministic fixture
  generator. Support a positional query and root, extension filters,
  case sensitivity, help and a JSON report path. Document precedence of
  arguments over settings and built-in defaults.
- [ ] Print matches in stable path and line order. Use exit 0 for matches,
  1 for no match and 2 for invalid input or an incomplete scan. Send
  diagnostics to stderr. Skip binary files with a documented detection rule.
- [ ] Add a PowerShell integration test beside [test-everyday.ps1](native/test-everyday.ps1).
  Compare stdout, stderr, status and parsed report across direct execution,
  default build and release build. Run the executable outside the source tree.
- [ ] Include a quick start for a fresh Windows machine, example output,
  troubleshooting, supported OS versions and a list of runtime dependencies.

**Exit test.** Search 1,000 generated files including one larger than 16 MiB.
Check every expected match, then repeat with a bad config, missing root,
unreadable file and interrupted report write. Verify the previous report
remains readable. Record peak memory, startup and sustained scan throughput.

### D. Preserve existing programs and make failures predictable

- [ ] Turn the [compatibility inventory](COMPATIBILITY.md) into assertions
  for all 62 original names. The current 60 entry points include aliases.
  Compare values, shapes, mutations, error behavior and precision against
  the Rust implementation at `d25f763`. Record intentional differences.
- [ ] Restore `chess_batch_generate` and seven-argument `search` against
  original call sites. Validate legal move sets, promotions, en passant,
  castling, terminal positions, depth and pruning controls. Retain the
  native one-ply and GPU comparisons as independent checks.
- [ ] Build a signature pass before body checking. Diagnose inconsistent
  returns, branch assignments, recursive calls and bad imports with filename,
  span and a relevant declaration. Test module cycles and repeated imports.
- [ ] Specify closure capture, object identity, dictionary lookup, thread
  sharing, exception propagation and resource cleanup. Exercise each on
  normal return, early exit and a thrown error. Check optimized and
  unoptimized results against the same expected values.

### E. Projects, tooling and releases

- [ ] Start with local projects. Define entry files, import roots, module
  visibility and manifest versions. Make `new`, `check`, `run`, `build`
  and `test` work from subdirectories. Keep single-file scripts working.
- [ ] Add path dependencies first, then version constraints, checksums,
  lockfiles, an offline cache and conflict diagnostics. Test a diamond
  dependency, a missing package and a corrupted download before publishing.
- [ ] Share parser locations between diagnostics, formatter and editor.
  Check formatter idempotence and semantic equivalence. Add completion,
  go-to-definition, rename and stack traces using source mappings.
- [ ] Automate Windows seed verification, bootstrap, core tests and artifact
  checksums. Document installation, updates, rollback and uninstall. Verify
  a clean installation with no compiler already on PATH.

### F. Persistent service and desktop client

- [ ] Extend [networking](stdlib/network.zw) with binary streams, partial
  reads, timeouts, cancellation, HTTP status and headers. Test slow peers,
  disconnects, large responses and certificate failures using local fixtures.
- [ ] Add SQLite bindings with parameterized queries, transactions and
  deterministic cleanup. Test rollback, lock contention and restart recovery.
- [ ] Extend [the shopping list](examples/shopping.zw) into a local service
  with create, list, update and delete operations. Add a [GUI](stdlib/gui.zw)
  client with resize handling, keyboard navigation and background requests.
  Verify two clients, a server restart and a cancelled operation without
  freezing the window or losing committed items.

### G. Systems and portability

Agree on the numeric and memory rules in sections 1–3 before freezing the
ABI. Move functions to typed IR incrementally with differential tests.
Validate struct layout and callbacks with an independent native harness.
Boot the existing ELF32 sample in an emulator and capture its output before
extending the target set. Track host OS, architecture, object format, ABI,
runtime facilities and test hardware separately for each new target.

### H. Accelerated workloads

Start with selective readback and correctness across host writes, aliases
and branches. Count transferred bytes as well as calls. Compare placement
decisions against forced CPU and GPU runs across several input sizes.
Then extend the CPU gradient checks to device execution. Require real
hardware results for each additional backend. Keep hardware-dependent runs
separate from the portable test suite.

### I. Remove the toolchain's dependency on other languages

There are two paths to maintain. A normal update starts with the previous
Zweriz release. Disaster recovery starts with the published seed and a
source archive. Testing only the update path could hide a broken bootstrap.

- [ ] **Record the current build.** Capture the seed digest, ordered inputs,
  generated compiler source, cross-compiler, three x64 stages and demo output
  from [bootstrap64.ps1](bootstrap64.ps1). Record the equivalent PE32 and
  ELF inputs from [bootstrap.ps1](bootstrap.ps1). Save expected hashes per
  revision, target and build configuration.
- [ ] **Move source assembly into Zweriz.** Implement a deterministic source
  packer. Compare scanner extraction, symbol renaming, embedded library
  escaping and line endings against the reference output. Test directories
  containing spaces, comments and reserved characters. Replace fragile
  substring boundaries with explicit module interfaces.
- [ ] **Break the bootstrap cycle.** The original seed cannot run a modern
  project manager. Provide a small seed-compatible first stage or a verified
  intermediate compiler with a documented rebuild from the old seed.
  Demonstrate how the first packer is built before requiring it. Keep the
  recovery inputs within the [seed limits](README.md#language-scope).
- [ ] **Remove growth limits.** Give the main compiler dynamically sized
  source, token, symbol and output storage. Compile modules separately,
  retain source locations and test a project larger than the seed limit.
  Keep the compact first stage isolated from normal program limits.
- [ ] **Replace build orchestration.** A Zweriz driver must create temporary
  directories, redirect binary streams, wait for children, propagate errors,
  compare artifacts and install atomically. On failure preserve the working
  compiler and identify the failing stage. Test with a corrupted seed.
- [ ] **Port the development tools.** Move tests, fixture generation,
  benchmark orchestration, documentation generation, package resolution,
  release archives and installer logic into Zweriz. During migration run
  both harnesses against deliberately failing fixtures and compare failures.
  Keep external compilers optional for comparative benchmarks.
- [ ] **Remove the x86 host requirement.** Publish a reproducible native
  x64 seed and its provenance from the old chain. Repeat for each supported
  development host. Retain the original chain as an independent recovery
  route and document when it requires x86 application support.

**Exit test.** Disconnect a clean Windows machine from the network. Start
from a read-only recovery archive with no installed Zweriz. Run the seed
entry point directly. Record every launched process and loaded dependency.
No PowerShell, shell scripts, Rust, Python, Node, external assembler, linker
or compiler may be required. Compare the final two compiler generations
byte for byte, run the core suite, build a user project and repeat from a
different directory. Repeat with a damaged archive and verify safe failure.
Publish the logs and hashes. Reproducibility alone cannot establish the
trustworthiness of the original seed, so retain source and provenance.

### J. Make the edit, debug and release cycle routine

- [ ] **Language reference.** Publish grammar, evaluation order, numeric
  conversions, Unicode indexing, equality, hashing, mutation, visibility,
  errors and concurrency rules. Separate ordinary scripts, `#word32` and
  GPU restrictions. Make every reference example executable in CI.
- [ ] **Reusable code.** Use a typed collection package to validate generic
  functions and types, constraints, iterators, optional values, result types,
  pattern matching and inference. Test invalid uses with actionable errors.
- [ ] **Fast feedback.** Add an interactive prompt with history, multiline
  input and help. Cache parsed modules and compiled dependencies. Invalidate
  changes to public interfaces, compiler flags and targets. Verify incremental
  and clean builds give equivalent results after edits and deletions.
- [ ] **Testing.** Provide fixtures, temporary directories, filtering,
  isolated tests, timeouts, seeded randomized tests, coverage and machine-
  readable results. Reproduce a failing seed from the command line. Make
  clock, randomness, filesystem and network access replaceable in tests.
- [ ] **Debugging.** Preserve file and line information through imports,
  inlining and optimized builds. Support breakpoints, stepping, stack frames,
  locals and crash reports. Diagnose a failure inside an installed package
  without editing the dependency or adding print statements.
- [ ] **Performance and reliability.** Provide CPU sampling, allocation
  counts, heap snapshots, leaked-handle reports and task traces. Use them
  to locate and fix one real memory leak and one slow operation. Measure
  cold launch and warm rebuilds separately on a named reference machine.
- [ ] **Maintenance.** Define supported versions, API stability, deprecation
  periods, migration tools and release notes. Test upgrading a project
  from the previous release, including databases and saved files. Preserve
  a working rollback route for both code and data.

**Exit test.** Give a fresh checkout with a failing dependency test to a
developer using only the shipped manual and tools. They must locate the
failure, fix it, format the project, regenerate docs, run the suite offline,
produce a release and recover the previous version.

### K. Close application gaps with maintained projects

Use the workflow table as the release checklist. Place broadly useful,
stable primitives in the standard library. Ship specialized packages with
examples, maintainers, supported targets and reproducible offline builds.

| Area | Work still required | Failure or boundary to exercise |
| --- | --- | --- |
| Text and internationalization | Unicode normalization, case folding, graphemes, search, regular expressions, formatting, locales and time zones | Combining characters, right-to-left text, DST transitions and invalid encodings |
| Data and archives | Streaming CSV, JSON, configuration files, binary codecs, compression, ZIP and checksums | Quoted multiline fields, truncated input, unsafe archive paths and bounded extraction |
| OS automation | File watching, permissions, pipes, signals, scheduled jobs, terminal input and process trees | Rename during a watch, full output pipes and cancellation with live children |
| Concurrency | Tasks, channels, locks, atomics, async I/O, cancellation, backpressure and cleanup | Slow consumers, worker failure, shutdown and repeated stress under load |
| Web and storage | DNS, HTTP server and client, TLS, routing, cookies, WebSockets, connection pools, transactions and migrations | Invalid certificates, request size limits, disconnects, concurrent writes and backup restoration |
| Browser applications | First serve HTML and CSS from Zweriz. For interactive clients add a WebAssembly target, browser bindings and reproducible asset packaging | Test browser input, navigation, offline operation and accessibility. Disclose any required JavaScript glue. |
| Desktop and games | Layout, fonts, accessibility, clipboard, dialogs, drawing, textures, audio, controllers and frame pacing | High DPI, keyboard-only use, resize, lost focus and a missing device |
| Science and engineering | Typed multidimensional arrays, statistics, linear algebra, plots, reproducible random streams and model serialization | Empty inputs, non-finite values, incompatible shapes and CPU versus GPU tolerances |
| Native integration | Headers or binding generation, shared libraries, callbacks, ownership across ABI boundaries and cross-compilation | Missing symbols, incompatible ABI versions, callback lifetime and resource release |

**Portability test.** Keep Windows x64 as the first complete host. Add
hosted Linux x64 with files, processes, networking, threads, debugging and
native package builds. The freestanding ELF32 sample covers a different
environment. Run the same CLI, service and package tests on both hosts
before declaring portability. Track macOS, ARM64 and other targets in a
support matrix with separate build, run, debug and self-hosting results.

### L. Prove daily use and independence

1. **Baseline.** List the actual tasks performed over a normal week,
   the language currently used for each, inputs, outputs, libraries,
   deployment environment and time spent. Add missing workflows to the
   table. Mark each as blocked, partial, independently usable or maintained.
2. **Migrate.** Run old and new programs against the same fixtures. Compare
   outputs, failures, resource use and installation steps. Keep real user
   data out of test archives. Restore backups before switching live work.
3. **Use Zweriz for 30 consecutive days.** Count each time a different
   language, shell script, external build tool or hosted service is required.
   Record the smallest reproduction, affected workflow and missing feature.
   Prioritize blockers by lost work and frequency. Add a regression test
   for every fix and repeat the affected workflow.
4. **Ship and recover.** During the trial, release one application update
   and one compiler update. Install on a second clean machine, reproduce a
   reported bug from a crash log, restore a backup and perform the offline
   recovery drill in I.
5. **Close the release.** Require 30 days with no forced language changes
   for the recorded daily work, all workflow examples maintained, passing
   clean-machine and recovery tests, and a public dependency inventory.
   Restart the qualifying window after a forced fallback. Report optional
   integrations and unsupported targets separately.

Keep a dated record with each release. A blank row means unverified.

| Task and previous language | Zweriz project and revision | Host and dependencies | Last real use | Last forced fallback and reason | Evidence and status |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

## Verification for every milestone

1. Follow [Rebuild and verify](README.md#rebuild-and-verify) from the
   project directory. Check all three x64 generations and run the listed
   tests using the freshly built compiler.
2. Run [device tests](native/test-devices.ps1) without GPU requirements.
   On an OpenCL machine add `-GPU` and [cache tests](native/test-cache.ps1).
   Run [GUI tests](native/test-gui.ps1) in an interactive desktop session.
   Record skipped environments explicitly.
3. Add a regression fixture for each fixed failure. Document limits,
   target support, error handling and a working example in the same change.
4. For performance changes, verify outputs first and report build time,
   process startup, warmup and steady-state samples separately. Preserve
   raw data, compiler revision, flags, OS and device details.

## Current status

The installed Windows x64 command is self-hosted. [bootstrap64.ps1](bootstrap64.ps1)
reproduces three identical x64 generations from the Windows x86 seed. The
installed compiler also rebuilt itself byte for byte. Windows, optimizer,
chess and device tests passed. See the [rebuild instructions](README.md).

The native chess UI completed 200 plies with a one-ply CPU search.
The [GPU comparison](chess/compare.zw) matched all 3,177 candidate scores
and 200 move choices on Iris Xe. Legal move generation runs on the CPU.
[Chess tests](native/test-chess.ps1) verify matrix operations, bounds checks,
temporary allocation reuse and opening position counts through depth three.

[GPU blocks](README.md#gpu-blocks) compile numeric functions, branches,
loops and indexed state updates into SPIR-V. Intel Iris Xe tests passed
for [65,537 arithmetic results](benchmarks/gpu.zw), [1,024 variable-length
loops and a prefix sum](benchmarks/control.zw), and a two-counter machine.

The Windows compiler supports source diagnostics, standalone checking
and test discovery. Keep a single native execution path. The ELF32 backend supports
the integer subset. Exercise its boot path separately from Windows tests.

## 1. Native Windows compilation and speed

- [x] Add `zweriz build file.zw` and `zweriz build file.zw --release`.
  Preserve direct script execution and the freestanding x86 target.
- [x] Check declared types on ordinary local assignments, known script
  arguments and explicit returns. Infer consistent function return types.
- [ ] Resolve forward signatures and reconcile types across control-flow
  joins. Specify integer overflow, division, floating-point and conversion rules.
- [x] Lower native arithmetic, checked loads, known direct calls, short-circuit
  expressions and conditional branches through [typed IR](native/ir.zw).
- [ ] Extend the IR to whole functions, including stores, loop back edges,
  object operations, closures and calls that still use the direct emitter.
- [ ] Share the IR with the freestanding backend. Preserve its 32-bit integer
  semantics and verify the self-hosting bootstrap before switching it over.
- [x] Implement x86-64 code generation, the Windows calling convention,
  stack frames, register allocation, branches, recursion and console output.
- [x] Write PE32+ executables directly, including sections, imports and
  relocations. Start with the demo and add the numeric benchmarks next.
- [x] Add bounded integer folding, unreachable statement elimination,
  unary function inlining, register allocation for simple numeric loops,
  SSE2 array initialization and ordered sum unrolling.
- [x] Allocate up to six registers for dependent numeric updates and vectorize
  double-precision matrix arithmetic with scalar tails.
- [x] Keep independent numeric locals in registers in simple counted loops
  with runtime bounds. Preserve fractional iteration and captured limits.
- [x] Measure individual optimization passes separately.

**Acceptance** — Build the demo and both benchmark workloads without invoking
an external compiler or linker. Run the resulting programs with only Windows
system libraries available. Compare results with known answers and record
compile time, startup time and steady-state performance separately.

## 2. Systems programming and independent bootstrap

- [ ] Add fixed-width signed and unsigned integers through 128 bits,
  floating-point types, structs, unions, enums and explicit layout controls.
- [x] Support zero-initialized byte buffers and checked unsigned 8-bit and
  32-bit little-endian access.
- [ ] Support stack storage, allocators, pointers, references, atomics,
  compile-time evaluation and target-specific inline assembly.
- [x] Support Win64 fixed-signature DLL calls, raw pointers, UTF-8 buffers
  and pointer-sized callbacks. Move the GUI into [stdlib/gui.zw](stdlib/gui.zw).
- [ ] Extend interoperability to structures by value, additional numerical
  types, variadic functions and more callback signatures.
- [x] Port the compiler, assembler, linker and required runtime services to
  Zweriz. Keep an auditable seed and document the rebuild procedure.
- [ ] Extend freestanding support to x86-64. Add ARM64 and RISC-V backends
  with separate tests for each platform and executable format.

**Acceptance** — Starting with the published seed and source, rebuild the
Windows compiler twice without C, C++, Rust, Python or Node. Compare the
resulting binaries byte for byte under reproducible build settings. Boot a
freestanding sample and verify its output independently of the Windows tests.

## 3. Memory safety and concurrency

Design the safety rules alongside phase 2, before stabilizing the public ABI.

- [ ] Define ownership, borrowing, lifetimes and deterministic cleanup.
- [ ] Add bounds-checked, zero-copy slices, optional values and explicit
  unsafe blocks for low-level access.
- [ ] Specify how closures capture values and how threads share data.
  Provide synchronization primitives and thread-safe collections.
- [ ] Add diagnostics for leaks, invalid references and data races.

**Acceptance** — Maintain compile-fail examples for use after free, invalid
borrows and unsafe sharing. Test cleanup on returns and exceptions. Run
long-lived allocation and multithreaded stress tests.

## 4. Everyday language features and compatibility

- [x] Exercise arrays, dictionaries, strings, interpolation, closures, classes,
  exceptions, modules and threads in [native tests](native/test-windows.ps1).
- [ ] Verify edge cases for those features against the original VM in milestone D.
- [ ] Add generics, interfaces or traits, pattern matching, destructuring,
  lambdas, iterators and structured error handling.
- [ ] Add async/await, cancellation, reflection and serialization support.
- [ ] Maintain one conformance suite for the original VM and native run and build modes.
  Include malformed input, runtime errors and source locations.

**Acceptance** — Run the original core test and chess examples from the
reference revision against both implementations. Assert computed values,
legal moves and error behavior. Ignore only
documented nondeterminism such as elapsed time and worker scheduling.

## 5. Standard library and applications

- [x] Bundle console input, short UTF-8 text files, string operations,
  vector helpers, environment lookup and numeric functions for Windows x64.
  Verify persistence across processes with the [shopping list](examples/shopping.zw).
- [x] Add HTTP, IPv4 TCP, mapped doubles, numeric DLL calls, shell output,
  random arrays, numerical methods and CPU neural-network training.
- [ ] Close the remaining [Rust VM compatibility gaps](COMPATIBILITY.md),
  including larger text files, catchable I/O failures and chess interfaces.

- [x] Emit native Windows GUI applications with one main window, Unicode
  labels, text fields, push buttons, keyboard focus and a blocking event loop.
  See the [example](examples/window.zw) and [desktop test](native/test-gui.ps1).
- [ ] Add responsive layout, resize events, multiple windows and custom drawing.

| Priority | Modules | Practical test |
| --- | --- | --- |
| First | Files, paths, processes, time, strings, collections, JSON | Build a command-line tool that reads configuration and writes results. |
| Next | TCP, UDP, HTTP, WebSockets, databases, established TLS and cryptography libraries | Build a service with persistent storage, timeouts and error handling. |
| Next | Math, numerical arrays, threads, async I/O, native library bindings | Run a parallel numerical application and call an external library. |
| Later | Windows, input, graphics, audio and UI | Package a desktop application that runs on a clean machine. |

**Acceptance** — Each module ships with API documentation, runnable examples,
tests for failure cases and a list of supported targets.

## 6. GPU and AI computing

- [x] Generate fused float32 SPIR-V kernels from ordinary numeric code,
  inline multi-statement helpers and dispatch through OpenCL.
- [x] Compile conditional branches, variable-trip loops, break, continue,
  early returns, checked indexing and mutable array state.
- [x] Dispatch scalar maps and simple independent indexed loops in parallel.
  Use ordered GPU execution for dependent writes.
- [x] Parallelize independent rectangular two-loop stores with matching
  subscripts. Implement sum, dot, minimum, maximum and row sums on the GPU.
- [x] Enumerate OpenCL platforms and GPU counts and select a device by index.
  The test machine exposed one platform and one GPU.
- [x] Reuse the context, queue, compiled kernels and device buffer in each process.
- [x] Add opt-in size-based CPU/GPU selection and asynchronous array dispatch.
- [x] Retain intermediate results across consecutive plain GPU maps that
  update the same local with a compatible buffer layout.
- [x] Share one transfer pair across connected maps with multiple live
  arrays, including branches that read a common input and combine results.
- [x] Keep connected maps resident across independent numeric assignments
  and CPU sums, with dependency checks for pending outputs and scalar writes.
- [ ] Read back only the array requested by the host while keeping other
  results resident across a wider range of CPU code.
- [ ] Calibrate placement by device and kernel cost.
- [x] Evaluate one-ply chess candidates with Zweriz GPU kernels and verify
  scores and moves against the CPU engine.
- [ ] Add a CUDA backend and validate it on NVIDIA hardware.
- [ ] Add tensors, device memory management, automatic transfers, kernel
  fusion, mixed precision and automatic differentiation.
- [x] Verify CPU reverse-mode differentiation for matrix arithmetic and
  activations with finite differences and a [training run](examples/train.zw).
- [ ] Evaluate Vulkan compute, multiple GPUs and distributed training after
  single-device correctness and performance are established.

**Acceptance** — Verify hardware execution, numerical tolerances and gradient
checks. Report compilation, transfer, kernel and end-to-end times separately.

## 7. Developer tools and distribution

- [ ] Add project creation, manifests, dependency resolution, lockfiles,
  package publishing and reproducible builds.
- [x] Provide `zweriz run`, `build`, `test` and `check`, assertion failures
  and file locations for parser and call-resolution errors.
- [ ] Provide `zweriz new`, `bench`, `add`, `fmt` and `doc`.
- [ ] Add a language server, VS Code integration, debugger, profiler,
  incremental builds and cross-compilation.

**Acceptance** — From a fresh installation, create a project, add a package,
run tests, debug a failure and distribute a standalone executable.

## Windows optimization measurements

The [pass benchmark](benchmarks/measure-passes.ps1) changes one switch
per comparison, checks every result and reverses process order for the
second round. Each median uses 14 timed samples after discarding the
first of eight in each round. Internal timers exclude compilation,
process startup, input creation, validation and printing. The
[raw samples](benchmarks/results/passes.csv) include the warmups.

| Workload | Release ms | Pass disabled ms | Disabled / release |
| --- | ---: | ---: | ---: |
| Runtime-bound loop register allocation | 0.546 | 1.342 | 2.46× |
| Unary function inlining | 1.196 | 10.288 | 8.60× |
| Constant folding | 1.275 | 1.579 | 1.24× |
| Local load folded into arithmetic | 1.367 | 2.124 | 1.55× |
| Ordered sum unrolling | 1.173 | 1.076 | 0.92× |
| Matrix SIMD and vector initialization | 0.797 | 29.306 | 36.77× |

Unrolling was slower for this 8,192-element ordered sum. The SIMD switch
also changes the matrix implementation from a library loop to emitted
instructions, so its ratio covers both effects. Dead-code elimination
reduced the executable with 200 unreachable prints from 16,384 to 10,240
bytes. Both versions returned 7.

## Iris Xe dispatch measurements

The [interleaved workload](benchmarks/gpu-interleaved.zw) runs three maps
and two CPU sums on separate 65,536-element arrays. Explicit waits between
maps took 1.749 ms with three uploads and three downloads. Allowing the CPU
sums to run between submissions took 1.309 ms with one upload and one
download (1.34×). The [release samples](benchmarks/results/gpu-interleaved.csv)
alternate order. Medians exclude the first warmup pair and cover 15 pairs.
Timing includes CPU work and final readback. Process launch and checks of
the CPU sum and every GPU output element are outside the timed region.

The [multi-array workload](benchmarks/gpu-multi.zw) computes two arrays
from one source and combines them in a third kernel. All three outputs
were checked element by element against CPU formulas for 65,536 inputs.
Inserting host length reads between kernels took 10.345 ms with three
uploads and three downloads. Grouping the maps took 5.920 ms with one
upload and one download (1.75×). These are medians of 15 alternating
[release samples](benchmarks/results/gpu-multi.csv) after excluding the
first pair for warmup. Timing covers allocation through readback and
excludes process startup and validation. Transfer counts measure calls,
not bytes. The grouped transfer includes all three output lanes.

The [resident workload](benchmarks/gpu-resident.zw) runs three kernels on
65,536 elements and checks the final sum against 4,294,967,296. Reading
the length between kernels required three uploads and three downloads.
Consecutive maps used one of each. Median elapsed time fell from 1.686 ms
to 0.719 ms (2.34×) on Iris Xe. Both paths include allocation, transfers,
dispatch and execution. Timing excludes process launch and checksum work.
The [release samples](benchmarks/results/gpu-resident.csv) alternate order.
Sample zero warms both paths and is excluded from the 15-pair median.
The baseline ran first and paid the initial driver and kernel setup cost.

Measured with the installed self-hosted x64 compiler on Intel Iris Xe.
[The workload](benchmarks/gpu-speed.zw) checks each output against one
native CPU thread. The figures below are median milliseconds for seven
calls following one warmup per workload. GPU wall time includes packing,
transfers, dispatch, execution and unpacking. Process launch is excluded.

| Inputs | CPU | GPU before caching | GPU with reuse | CPU time / cached GPU time |
| --- | ---: | ---: | ---: | ---: |
| 1,024 | 1.755 | 75.416 | 0.523 | 3.36× |
| 65,536 | 114.439 | 73.942 | 2.283 | 50.14× |
| 65,536 with 16 evaluations each | 1842.172 | 151.514 | 24.241 | 76.00× |

The first 1,024-element GPU call took 74.62 ms. The larger input reused
its kernel. The first 16-evaluation call built a second kernel and took
95.33 ms. The host uses doubles and the GPU uses float32. The inputs
were chosen so both paths agree. Performance depends on system load.

Run [profile-gpu.ps1](benchmarks/profile-gpu.ps1) for timing and checksums.
[Earlier samples](benchmarks/results/gpu-samples.csv) and
[cached samples](benchmarks/results/gpu-cached.csv) come from separate runs.
CPU and GPU wall times use the production build. Setup and OpenCL event
times come from a separate instrumented executable and should not be
added to the wall times.

[The overlap benchmark](benchmarks/gpu-overlap.zw) alternates serial and
asynchronous execution of the same independent work. The [raw samples](benchmarks/results/gpu-overlap.csv)
show medians of 45.67 ms serial and 26.09 ms overlapped after warmup.
One kernel build served all 20 dispatches.

## Self-hosted x64 measurements

Measured on Windows with an Intel Core i5-1145G7. All times are milliseconds.
These measurements predate the GPU and matrix SIMD update. The tested
compiler had SHA-256 `64368ADEE6A8BEB5EFBFCCBC928F13C187B9A5E9BD6D68BF7AEEBC05BF3D4840`.

| Workload | Zweriz default | Zweriz --no-opt | GCC 16.2 -O3 | Rust 1.100.1 opt-level=3 |
| --- | ---: | ---: | ---: | ---: |
| Build including compiler launch, one run | 25.76 | 26.74 | 8464.81 | 2891.82 |
| Process startup and exit | 15.70 | 16.38 | 17.21 | 19.52 |
| 20,000 dependent floating-point updates | 0.04059 | 0.26865 | 0.03775 | 0.03858 |
| 128 ordered sums of 65,536 elements | 8.6994 | 8.6832 | 7.9914 | 8.0753 |

The [harness](benchmarks/measure.ps1) runs [speed.zw](benchmarks/speed.zw)
and optional external reference programs twice, reversing tool order for
the second round. Each round uses eight samples, discards the first from
the timing median and checks every result. Each scalar sample averages
1,024 batches. Both workloads use internal timers excluding launch and I/O.
Startup measures seven launches after warmup using an empty Zweriz program
and early exit in the reference programs. GCC uses -ffp-contract=off.
Build times include toolchain initialization and can vary substantially.

The arithmetic loop sped up 6.62 times. Ordered sum time was effectively
unchanged. These tests cover two workloads and do not establish general
performance parity. Raw samples are saved in [workloads.csv](benchmarks/results/workloads.csv)
and [startup.csv](benchmarks/results/startup.csv).

### Proposed release-mode targets

Measure throughput as `C elapsed time / Zweriz elapsed time × 100%` for the
same verified work. These targets guide optimization and are not measured
results or upper limits.

| Workload | Target throughput relative to optimized C |
| --- | ---: |
| Integer and floating-point arithmetic | 95–105% |
| Function calls and memory operations | 95–100% |
| Arrays and SIMD | 95–110% |
| Multithreading | 90–105% |
