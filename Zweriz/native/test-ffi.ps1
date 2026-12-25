param([string]$Executable=(Get-Command zweriz.exe -ErrorAction Stop).Source)
$ErrorActionPreference='Stop'
$compiler=(Resolve-Path -LiteralPath $Executable).Path
$root=Split-Path -Parent $PSScriptRoot
$folder=[IO.Directory]::CreateDirectory("$root\target\windows\ffi-$([guid]::NewGuid())").FullName
Push-Location $folder
try {
    @'
extern "kernel32.dll" GetCurrentProcessId() -> u32
extern "kernel32.dll" GetModuleHandleW(ptr) -> ptr
extern "kernel32.dll" GetSystemTimeAsFileTime(ptr) -> void
extern "ucrtbase.dll" ldexp(f64,i32) -> f64
extern "ucrtbase.dll" pow(f64,f64) -> f64
fn test_twice(x) { return ldexp(x,1) }
fn test_holder() -> buffer { return mem.static(8) }
'@ | Set-Content test.zw -Encoding ascii
    @'
import test
print(GetCurrentProcessId()>0)
print(test.twice(1.25))
print(pow(3,4))
ptr1=GetModuleHandleW(ffi.ptr(0))
mem.storePtr(test.holder(),0,ptr1)
print(ffi.number(mem.loadPtr(test.holder(),0))==ffi.number(ptr1))
scratch {
    stamp=mem.alloc(8)
    GetSystemTimeAsFileTime(ffi.ptr(stamp))
    print(mem.load32(stamp,4)>0)
}
print(ffi.string(ffi.utf8(f"value {2+3}")))
print(ffi.string(ffi.utf8("abc")))
print(ffi.string(ffi.utf8(""))+"empty")
'@ | Set-Content main.zw -Encoding ascii
    foreach ($mode in 'release','no-opt') {
        & $compiler build main.zw "--$mode" -o "$mode.exe"
        if ($LASTEXITCODE) { throw "FFI compile failed for $mode" }
        $r=& ".\$mode.exe"
        if ($LASTEXITCODE -or ($r -join '|') -ne 'true|2.5|81|true|true|value 5|abc|empty') { throw "FFI failed $r" }
    }
    foreach ($case in 'GetModuleHandleW(1)','GetCurrentProcessId(1)','ldexp("abc",2)','mem.storePtr(test.holder(),1,0)','ffi.callback(test_twice)') {
        $name=[guid]::NewGuid()
        "import test $case" | Set-Content "$name.zw" -Encoding ascii
        $diagnostic=& $compiler build "$name.zw"
        if (!$LASTEXITCODE -or (Test-Path "$name.exe")) { throw "Expected rejection of $case" }
    }
    Copy-Item "$root\stdlib\gui.zw" .
    ('import gui' + [char]10 + (Get-Content "$root\examples\window.zw" -Raw)) | Set-Content local.zw -Encoding utf8NoBOM
    & $compiler build local.zw
    if ($LASTEXITCODE) { throw 'Project-local GUI failed to compile' }
    & $compiler build "$root\examples\window.zw" -o bundled.exe
    if ($LASTEXITCODE -or (Get-FileHash local.exe).Hash -ne (Get-FileHash bundled.exe).Hash) {
        throw 'Project-local library and built-in package differ'
    }
    Write-Output 'FFI calls, pointers, mixed signatures, strings, rejection tests and local GUI module passed'
} finally { Pop-Location }
