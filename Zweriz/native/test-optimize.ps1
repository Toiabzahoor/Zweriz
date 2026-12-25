param([string]$Executable = (Get-Command zweriz.exe -ErrorAction Stop).Source)
$ErrorActionPreference='Stop'
$compiler=(Resolve-Path -LiteralPath $Executable).Path
$folder=New-Item -ItemType Directory -Path "$PSScriptRoot\..\target\windows\opt-$([guid]::NewGuid())"
Push-Location $folder
try {
    @'
fn triple(x) { return x*3 }
fn early(x) { return x+1 print("discard this literal") }
print(triple(11))
print(early(41))
print(9876+543*2)
print(12-3-4)
print(12-(3-4))
print(6*2+5*3)
print(1+2*3/4)
print(1+2*0.5)
x=3
for i=2 to 6 { x=x*2+1 }
print(x)
print(i)
for i=4 to 2 { x=x/2 }
print(x)
print(i)
for i=0 to 4 { x=x+1*2 }
print(x)
for i=0 to 2 { x=x*0.5/2-1 }
print(x)
a=1 b=2 c=3
for i=0 to 3 { a+=b b=b*c-1 c+=a }
print(a) print(b) print(c)
for i=0 to 10 { print(sum(ones(i))) }
print(sum([10000000000000000,1,-10000000000000000,1]))
'@ | Set-Content cases.zw -Encoding ascii
    $expected='33|42|10962|5|13|27|2.5|2|63|6|63|4|71|3.1875|37|405|51|0|1|2|3|4|5|6|7|8|9|1'
    foreach ($mode in 'release','no-opt','default') {
        $flags=@()
        if ($mode -ne 'default') { $flags=@("--$mode") }
        & $compiler build cases.zw @flags -o "$mode.exe"
        if ($LASTEXITCODE) { throw "Compilation failed for $mode" }
        $result=& ".\$mode.exe"
        if ($LASTEXITCODE -or ($result -join '|') -cne $expected) { throw "$mode produced $result" }
        $bytes=[IO.File]::ReadAllBytes("$folder\$mode.exe")
        $hex=[Convert]::ToHexString($bytes)
        $optimized=$mode -ne 'no-opt'
        if ([Text.Encoding]::ASCII.GetString($bytes).Contains('discard this literal') -eq $optimized) {
            throw "Unexpected unreachable literal for $mode"
        }
        # Pair store, register-resident recurrence, folded 10962 and inlined triple(11).
        foreach ($pattern in '660F11074883C710','F20F59C1F20F58C2FFC9','F20F58C1F20F59CA','B8D22A0000F20F2AC0','B80B000000F20F2AC066480F7EC050B803000000') {
            if ($hex.Contains($pattern) -ne $optimized) { throw "Unexpected code for $mode and $pattern" }
        }
    }
    if ((Get-FileHash default.exe).Hash -ne (Get-FileHash release.exe).Hash) { throw 'Default differs from release' }
    Write-Output 'Optimizer code and output checks passed'
} finally {
    Pop-Location
}
