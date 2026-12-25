param([string]$Executable=(Get-Command zweriz.exe -ErrorAction Stop).Source)
$ErrorActionPreference='Stop'
$tool=(Resolve-Path -LiteralPath $Executable).Path
$root=Split-Path -Parent $PSScriptRoot
$dir=New-Item -ItemType Directory -Path "$root/target/windows/library-$([guid]::NewGuid())"
Push-Location $dir
try {
    [IO.File]::WriteAllBytes("$dir/input.bin",[byte[]]([BitConverter]::GetBytes(1.25)+[BitConverter]::GetBytes(-6.75)+42))
    [IO.File]::WriteAllBytes("$dir/empty.bin",[byte[]]@())
    @'
data=mmap.load_f64("input.bin")
assert(io.ok() and len(data)==2)
assert(data[0]==1.25 and data[1]==-6.75)
assert(len(mmap.load_f64("empty.bin"))==0 and io.ok())
assert(len(mmap.load_f64("missing.bin"))==0 and not io.ok())
assert(ffi.load("nonexistent-zweriz-library.dll")==0)
lib=ffi.load("ucrtbase.dll")
assert(lib>0)
assert(ffi.call(lib,"floor",3.25)==3)
assert(ffi.call(lib,"pow",2,5)==32)
assert(string.trim(os.cmd("echo success"))=="success")
assert(io.ok())
print("passed")
'@ | Set-Content system.zw -Encoding ascii
    foreach ($mode in 'release','no-opt') {
        $system=& $tool run system.zw "--$mode"
        if ($LASTEXITCODE -or $system -ne 'passed') { throw "System failure $mode $system" }
        $numeric=& $tool test "$root/benchmarks/numerics-tests.zw" "--$mode"
        if ($LASTEXITCODE -or $numeric[-1] -ne 'Tests passed: 5') { throw "Numerics failure $mode $numeric" }
        $trained=& $tool run "$root/examples/train.zw" "--$mode"
        if ($LASTEXITCODE -or $trained[-1] -ne '3' -or [Math]::Abs([double]$trained[-2]-2) -gt 0.000001) { throw "Training failed $mode $trained" }
    }
    foreach ($bad in 'nn.dropout([1],1)','random.randint(3,2)','nn.backward(ones(2))','ffi.call(0,"pow",2,3)','dll=ffi.load("ucrtbase.dll") ffi.call(dll,"missing_symbol")','dll=ffi.load("ucrtbase.dll") ffi.call(1.25,"floor",1)') {
        $source="runtime-$([guid]::NewGuid()).zw"
        $bad | Set-Content $source -Encoding ascii
        $result=& $tool $source
        if ($LASTEXITCODE -ne 1 -or $result -notcontains 'Invalid array') { throw "Unexpected invalid operation $bad $result" }
    }
    foreach ($bad in 'nn.relu(4)','random.uniform(3,4)','ffi.call(1,"pow",1,2,3,4,5)','math.gradient("abc",1)') {
        $source="compile-$([guid]::NewGuid()).zw"
        $bad | Set-Content $source -Encoding ascii
        $result=& $tool check $source
        if (!$LASTEXITCODE -or !$result) { throw "Expected compile failure $bad" }
    }
    Write-Output 'Numerics, derivatives, training, mapped doubles, command output and dynamic FFI passed'
} finally { Pop-Location }
