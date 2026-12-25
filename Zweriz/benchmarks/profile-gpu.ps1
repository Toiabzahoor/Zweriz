# Build a private profiling compiler. Keep event collection out of the
# production compiler and use only production runs for end-to-end times.
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$folder=[IO.Directory]::CreateDirectory("$root\target\gpu-timing").FullName
& "$root\bootstrap64.ps1" -SourceOnly
$s=Get-Content "$root\target\amd64\compiler.zw" -Raw
$helpers=@'
fn print_metric() {
    rval()
    display(0)
    iconst(10)
    windows_call(get(17))
}
fn host_elapsed(a,b) {
    gpu_load(b)
    xval()
    op("f20f5c8424")
    dword(a)
    iconst(1000)
    op("f20f2ac8f20f59c1")
    print_metric()
}
fn event_elapsed(slot) {
    gpu_api("clGetEventProfilingInfo",0,0-slot,4738,8,-10224,0,0,0,0,0)
    gpu_api("clGetEventProfilingInfo",0,0-slot,4739,8,-10232,0,0,0,0,0)
    gpu_load(232)
    op("482b8424")
    dword(224)
    op("f2480f2ac0")
    iconst(1000000)
    op("f20f2ac8f20f5ec1")
    print_metric()
    gpu_api("clReleaseEvent",0,0-slot,0,0,0,0,0,0,0,0)
}
'@
$s=$s.Replace('"clCreateCommandQueue",144,-136,-104,0,','"clCreateCommandQueue",144,-136,-104,2,')
# Only instrument the map benchmark. Reductions have a different number
# of events and use these stack slots for their own transfer offsets.
$begin=$s.IndexOf('fn enqueue_kernel() {',[StringComparison]::Ordinal)
$end=$s.IndexOf('fn device_begin(serial) {',$begin,[StringComparison]::Ordinal)
if ($begin -lt 0 -or $end -le $begin) { throw 'Missing map profiling boundaries' }
$prefix=$s.Substring(0,$begin)
$suffix=$s.Substring($end)
$s=$s.Substring($begin,$end-$begin)
$s=$s.Replace('    gpu_context()', "    clock_value() gpu_save(256)`n    gpu_context()`n    clock_value() gpu_save(264)")
$s=$s.Replace('    gpu_buffer()', "    clock_value() gpu_save(272)`n    gpu_buffer()")
$s=$s.Replace('1,0,-10120,0,0,0,0)','1,0,-10120,0,0,0,-10192)')
$s=$s.Replace('1,0,-128,-112,0,0,0)','1,0,-128,-112,0,0,-10200)')
$s=$s.Replace('"clEnqueueWriteBuffer",0,-144,-184,0,0,-128,-112,0,0,0)','"clEnqueueWriteBuffer",0,-144,-184,0,0,-128,-112,0,0,-10208)')
$s=$s.Replace('    cache_inc(56)', @'
    cache_inc(56)
    host_elapsed(256,264)
    host_elapsed(264,272)
    event_elapsed(208)
    event_elapsed(192)
    event_elapsed(200)
'@.TrimEnd())
[IO.File]::WriteAllText("$folder\profile.zw",$prefix+$helpers+[char]10+$s+$suffix)
zweriz build "$folder\profile.zw" -o "$folder\profiler.exe"
if ($LASTEXITCODE) { throw 'Profiler compilation failed' }
foreach ($mode in 'stock','profiled') {
    $tool=if ($mode -eq 'stock') { (Get-Command zweriz.exe).Source } else { "$folder\profiler.exe" }
    & $tool build "$PSScriptRoot\gpu-speed.zw" -o "$folder\$mode.exe"
    if ($LASTEXITCODE) { throw "Compilation failed for $mode" }
    & "$folder\$mode.exe" > "$folder\$mode.txt"
    if ($LASTEXITCODE) { throw "Execution failed for $mode" }
}
& "$PSScriptRoot\gpu-report.ps1"
