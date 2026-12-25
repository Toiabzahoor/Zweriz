param([string]$Executable = (Get-Command zweriz.exe -ErrorAction Stop).Source)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$folder = New-Item -ItemType Directory -Path "$root\target\windows\pe-$([guid]::NewGuid())"
Copy-Item -LiteralPath $Executable -Destination "$folder\zweriz.exe"
Copy-Item -LiteralPath "$root\native\demo.zw","$root\benchmarks\speed.zw" -Destination $folder
$oldPath = $env:PATH
Push-Location $folder
try {
    $env:PATH = "$folder;$env:SystemRoot\System32"
    @'
fn twice(n: f64) -> f64 { return n * 2 }
fn fib(n) { if n < 2 { return n } return fib(n-1) + fib(n-2) }
fn four(a,b,c,d) { x = a+b return x*c-d }
fn choose(n) { if n < 2 { x = 5 } else { x = 7 } return x }
fn early(x) { return x + 2 print("unreachable") }
fn counter(n) {
    s = 0
    for i = 0 to n {
        if i == 2 { continue }
        if i >= 7 { break }
        s += i
    }
    return s
}
message: str = "100% native"
print(message)
print(fib(10))
print(four(2,3,4,5))
print(choose(0)+choose(4))
print(counter(10))
print(early(5))
a: array = [1,2,3,4,5,6,7]
a[2] *= 3
print(sum(a))
print(sum(ones(0)))
print(sum(zeros(8)))
print(len(a))
print(a[2])
number: f64 = 1.25
print(twice(number) + sqrt(16))
print((2 + 4) / 3)
ok: bool = number != 1
print(ok)
print(number > 5)
print(number <= 2)
print(sum(ones(1)))
print(sum(ones(2)))
print(sum(ones(9)))
print(sum([10000000000000000,1,-10000000000000000,1]))
print(false and a[20] == 1)
print(true or a[-1] == 0)
print(not (ok and false))
total=0
for x in a { if x == 2 {continue} total += x }
print(total)
'@ | Set-Content 'more tests.zw' -Encoding ascii
    foreach ($mode in @('no-opt','release')) {
        $flags = @("--$mode")
        foreach ($name in @('demo','more tests','speed')) {
            zweriz build "$name.zw" @flags -o "$name-$mode.exe"
            if ($LASTEXITCODE) { throw "$mode build failed for $name" }
            $bytes = [IO.File]::ReadAllBytes("$folder\$name-$mode.exe")
            $pe = [BitConverter]::ToInt32($bytes,60)
            if ([BitConverter]::ToUInt32($bytes,$pe) -ne 0x4550 -or
                [BitConverter]::ToUInt16($bytes,$pe+4) -ne 0x8664 -or
                [BitConverter]::ToUInt16($bytes,$pe+24) -ne 0x20b) { throw 'Invalid PE32+' }
            $output = & ".\$name-$mode.exe"
            if ($LASTEXITCODE) { throw "Program failed for $name" }
            $ref = zweriz "$name.zw"
            if ($LASTEXITCODE) { throw "Direct execution failed for $name" }
            if ($name -eq 'more tests' -and ($output -join '|') -cne '100% native|55|15|12|19|7|34|0|0|7|9|6.5|2|true|false|true|1|2|9|1|false|true|true|32') {
                throw "Unexpected results: $output"
            }
            if ($name -eq 'speed') {
                if ($output.Count -ne 32 -or $ref.Count -ne 32) { throw 'Wrong sample count' }
                for ($j=0;$j -lt 32;$j+=4) {
                    if ([double]$output[$j] -le 0 -or [double]$output[$j+2] -le 0 -or
                        [math]::Abs([double]$output[$j+1] - 2476.1472605675231) -gt 1e-7 -or
                        [double]$output[$j+3] -ne 8388864) { throw 'Numeric mismatch' }
                }
            } elseif (($output -join '|') -cne ($ref -join '|')) {
                throw "Mismatch for $name in $mode. Actual $output expected $ref"
            }
        }
        foreach ($expr in @('a = ones(2) print(a[-1])','a = [1] a[1] = 2','print(zeros(1.5)[0])')) {
            $case="bounds-$([guid]::NewGuid())"
            $expr | Set-Content "$case.zw" -Encoding ascii
            zweriz build "$case.zw" @flags
            if ($LASTEXITCODE) { throw 'Bounds build failed' }
            $result = & ".\$case.exe"
            if ($LASTEXITCODE -ne 1 -or $result -notmatch 'Invalid array') { throw 'Missing bounds error' }
        }
        foreach ($bad in @('print(unknown)','x: bool = 1','x=1 x="changed"','fn f(x){return x} f()','break','x = +')) {
            $case="bad-$([guid]::NewGuid())"
            $bad | Set-Content "$case.zw" -Encoding ascii
            $errorOutput = zweriz build "$case.zw" @flags 2>&1
            if (!$LASTEXITCODE -or (Test-Path "$case.exe")) { throw "Invalid input accepted: $bad" }
        }
    }
    'protect' | Set-Content unrelated.exe -Encoding ascii
    $message = zweriz build demo.zw -o unrelated.exe 2>&1
    if (!$LASTEXITCODE -or (Get-Content unrelated.exe) -ne 'protect') {throw 'Unrelated file replaced'}
    Write-Output 'PE32+ tests passed'
} finally {
    $env:PATH = $oldPath
    Pop-Location
}
