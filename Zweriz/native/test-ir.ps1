param([string]$Executable = (Get-Command zweriz.exe -ErrorAction Stop).Source)
$ErrorActionPreference='Stop'
$compiler=(Resolve-Path -LiteralPath $Executable).Path
$folder=New-Item -ItemType Directory -Path "$PSScriptRoot\..\target\windows\ir-$([guid]::NewGuid())"
Push-Location $folder
try {
    @'
fn add(x: f64,y: f64) -> f64 { return x+y }
fn valid(x: f64) { return x>0 }
fn label() { return "ok" }
fn vector() { return [3,4] }
fn first(v: array) -> f64 { return v[0] }
fn bounds(low: f64,high: f64) {
    x=0 step=2
    for i=low to high { x+=step }
    print(x) print(i)
}
v=vector()
m=ones(2,3)
m[1,2]=9
if valid(v[0]) and add(m[1,2],v[1])==13 { print(label()+"!") }
print(false and v[999]>0)
print(true or m[9,9]<0)
print(first(vector()))
print(valid(0))
print(-v[1])
i=0
while i<7 { i+=1 if i==4 { break } }
print(i)
bounds(2,7)
bounds(3,2)
bounds(-1.5,2)
bounds(0,0)
n=4
for i=0 to n { n+=2 }
print(n) print(i)
'@ | Set-Content example.zw -Encoding ascii
    $dump=& $compiler ir example.zw
    if ($LASTEXITCODE) { throw "IR failed $dump" }
    foreach ($pattern in 'f64 checked_load','bool and_then','bool or_else','bool branch_false','f64 call add','bool call valid','array call vector') {
        if (!($dump -match $pattern)) { throw "Missing $pattern in IR" }
    }
    foreach ($mode in 'release','no-opt','no-regalloc','no-load-fusion') {
        & $compiler build example.zw "--$mode" -o "$mode.exe"
        if ($LASTEXITCODE) { throw "Build failed $mode" }
        $output=& ".\$mode.exe"
        if ($LASTEXITCODE -or ($output -join '|') -ne 'ok!|false|true|3|false|-4|4|10|7|0|3|8|2.5|0|0|12|4') { throw "IR results differed $mode $output" }
        $hex=[Convert]::ToHexString([IO.File]::ReadAllBytes("$folder\$mode.exe"))
        if ($hex.Contains('F20F10642410F20F106C2408660F2EEC') -ne ($mode -in 'release','no-load-fusion')) { throw "Dynamic register allocation $mode" }
        if ($hex.Contains('66480F6EC0F20F5885') -ne ($mode -in 'release','no-regalloc')) { throw "Local load fusion $mode" }
    }
    foreach ($bad in 'fn f(a: f64) { return a } print(f([1]))','fn f(a: array) { return a } print(f(1))','fn f() -> f64 { return true }','x: bool=true x=3','fn f(a: str) { a=3 }','x: matrix=ones(2)') {
        $bad | Set-Content bad.zw -Encoding ascii
        $msg=& $compiler check bad.zw
        if (!$LASTEXITCODE -or !($msg -match 'Expected .*received') -or !($msg -match 'bad.zw:1:')) { throw "Wrong diagnostic for $bad $msg" }
    }
    Write-Output 'Typed expression IR, branches, calls, dynamic bounds and annotation diagnostics passed'
} finally { Pop-Location }
