param([string]$Executable=(Get-Command zweriz.exe -ErrorAction Stop).Source)
$ErrorActionPreference='Stop'
$compiler=(Resolve-Path -LiteralPath $Executable).Path
$root=Split-Path -Parent $PSScriptRoot
$folder=[IO.Directory]::CreateDirectory("$root\target\windows\plain-$([guid]::NewGuid())").FullName
Push-Location $folder
try {
    $demo=& $compiler "$root\examples\plain.zw"
    if ($LASTEXITCODE -or ($demo -join '|') -ne 'You won with 20 points!|Hooray!|Hooray!|Hooray!') { throw "Example failed $demo" }
    @'
fn say(x) { print(x) }
let=4 set=5 repeat=6 function=7 is=8 end=9
say(let+set+repeat+function+is+end)
for each in [7] { print(each) }
let n be 4
repeat n times
    set n to n - 1
    if n is 2 then continue end
    repeat 5 times
        say n
        break
    end
end
repeat 0 times say "bad" end
repeat -2 times say "bad" end
repeat 2.8 times say "ok" end
while n is less than 3 do
    n += 1
end
if n is not 3 then say "bad" else say "good" end
say n is greater than 2 and n is at most 3
if n==3 { say "mixed" }
'@ | Set-Content main.zw -Encoding ascii
    foreach ($mode in 'release','no-opt') {
        & $compiler build main.zw "--$mode" -o "$mode.exe"
        if ($LASTEXITCODE) { throw "Build failed for $mode" }
        $out=& ".\$mode.exe"
        if ($LASTEXITCODE -or ($out -join '|') -ne '39|7|3|1|0|ok|ok|good|true|mixed') { throw "Unexpected $mode result $out" }
    }
    foreach ($bad in 'if true then say 1','repeat 3 say 1 end','set missing to 4','repeat "x" times end','let x be 4 if x is at 2 then end') {
        $bad | Set-Content bad.zw -Encoding ascii
        $message=& $compiler build bad.zw
        if (!$LASTEXITCODE -or !$message -or (Test-Path bad.exe)) { throw "Expected diagnostic for $bad" }
    }
    'Plain syntax, mixed syntax, loop control and diagnostics passed'
} finally { Pop-Location }
