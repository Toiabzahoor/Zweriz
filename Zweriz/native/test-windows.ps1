param([string]$Executable = (Get-Command zweriz.exe -ErrorAction Stop).Source)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$folder = New-Item -ItemType Directory -Path "$root\target\windows\check-$([guid]::NewGuid())"
Copy-Item -LiteralPath $Executable -Destination "$folder\zweriz.exe"
Copy-Item -LiteralPath "$root\test.zw" -Destination "$folder\test.zw"
$oldPath = $env:PATH
Push-Location $folder
try {
    $env:PATH = "$folder;$env:SystemRoot\System32"
    $output = zweriz test.zw
    if ($LASTEXITCODE) { throw 'test.zw failed' }
    foreach ($text in @('Adding 10 and 20 gives 30','Sum of array elements: 100',
            'Running Zweriz version 0.2','7 times 5 using closure is 35',
            '7 times 10 using closure is 70','Robot Z-Bot 9000 has 65% battery remaining.',
            'Safely caught the error: Simulated Critical Error!', 'Thread 1 counted to 500',
            'Thread 2 counted to 500','Total concurrent sum: 1000',
            'Square root of 144 is 12','Max of 10 and 99 is 99')) {
        if ($output -notcontains $text) { throw "Missing output $text" }
    }
    if ($output -match 'never see') { throw 'throw did not unwind' }
    'fn fib(n) { if n < 2 { return n } return fib(n-1)+fib(n-2) }' |
        Set-Content fib.zw -Encoding ascii
    'import fib print(fib(10)) print([1,2,3][1])' |
        Set-Content 'a different file.zw' -Encoding ascii
    $other = zweriz 'a different file.zw'
    if ($LASTEXITCODE -or ($other -join ',') -ne '55,2') { throw 'Recursion/import failed' }
    'print(1 +' | Set-Content bad.zw -Encoding ascii
    $errorOutput = zweriz bad.zw 2>&1
    if (!$LASTEXITCODE) { throw 'Invalid input accepted' }
    @'
import fib
fn test_fib() { assert(fib(10)==55) }
fn test_vector() { assert(sum([2,3,4])==9) }
'@ | Set-Content cases.zw -Encoding ascii
    $checked = zweriz check cases.zw
    if ($LASTEXITCODE -or $checked -cne 'Check passed' -or (Test-Path cases.exe)) { throw "Check emitted output or ran code $checked" }
    $cases = zweriz test cases.zw
    if ($LASTEXITCODE -or ($cases -join '|') -cne 'Running test_fib|Running test_vector|Tests passed: 2') { throw "Test discovery failed $cases" }
    $other = zweriz run 'a different file.zw'
    if ($LASTEXITCODE -or ($other -join ',') -ne '55,2') { throw 'Run command failed' }
    "fn test_failure() {`n    assert(1==0)`n}" | Set-Content failure.zw -Encoding ascii
    $failure = zweriz test failure.zw
    if ($LASTEXITCODE -ne 1 -or $failure -notcontains 'Assertion failed at line 2') { throw "Missing assertion failure $failure" }
    'print("unexpected execution")' | Set-Content passive.zw -Encoding ascii
    $checked = zweriz check passive.zw
    if ($LASTEXITCODE -or $checked -cne 'Check passed') { throw 'check executed the script' }
    $none = zweriz test passive.zw
    if (!$LASTEXITCODE -or $none -contains 'unexpected execution') { throw 'Empty test suite passed' }
    'import invalid_module' | Set-Content entry.zw -Encoding ascii
    "fn broken() {`n    return missing(1)`n}" | Set-Content invalid_module.zw -Encoding ascii
    $diagnostic = zweriz check entry.zw
    if (!$LASTEXITCODE -or $diagnostic -notcontains 'invalid_module.zw:2:12' -or $diagnostic -notcontains 'Unknown function missing') { throw "Missing import diagnostic $diagnostic" }
    'print(1' | Set-Content syntax.zw -Encoding ascii
    $diagnostic = zweriz check syntax.zw
    if (!$LASTEXITCODE -or $diagnostic -notcontains 'syntax.zw:2:1' -or $diagnostic -notcontains 'Expected )') { throw "Missing parser diagnostic $diagnostic" }
    zweriz --x86
    if ($LASTEXITCODE) { throw 'ELF build failed' }
    # Independent reference from bootstrap.ps1 and the checked-in zw32 seed.
    if ((Get-FileHash "$folder\x86.elf").Hash -ne '50847503BCACF39328F2D3E85652AE46B367E8CDC13754B36800F12A4AF1F98E') {
        throw 'Compiler ELF differs from the 32-bit bootstrap'
    }
    zweriz build test.zw --release
    if ($LASTEXITCODE) { throw 'Core program failed to build' }
    $compiled = .\test.exe
    if ($LASTEXITCODE -or (($compiled -notmatch 'Slept for') -join '|') -cne (($output -notmatch 'Slept for') -join '|')) {
        throw 'Compiled and direct execution differ'
    }
    Write-Output 'Isolated Windows native and ELF checks passed'
} finally {
    $env:PATH = $oldPath
    Pop-Location
}
