param([string]$Executable = (Get-Command zweriz.exe -ErrorAction Stop).Source)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$compiler = (Resolve-Path -LiteralPath $Executable).Path
$folder = New-Item -ItemType Directory -Path "$root\target\windows\chess-$([guid]::NewGuid())"
Push-Location $folder
try {
    @'
a=zeros(2,3)
a[0,1]=4
b=math.shift2d(a,1,1)
print(b[1,2])
print(sum(b*ones(2,3)))
print(sum(blend(b==4,ones(2,3),zeros(2,3))))
print(sum([1,2,3,4][1:3]))
print("score: " + 4 + "!")
for i=0 to 100 {
    scratch {
        t=zeros(8192)
        if t[0]!=0 { print("dirty memory") }
        t[0]=5
    }
}
'@ | Set-Content matrix.zw -Encoding ascii
    $result = & $compiler matrix.zw
    if ($LASTEXITCODE -or ($result -join '|') -cne '4|4|1|5|score: 4!') { throw "Matrix regression $result" }
    foreach ($source in @('a=zeros(2,3) print(a[0,3])','a=zeros(2,3) a[2,0]=1',
        'print([1,2][0:3])','print([1,2][0.5:1])','print(sum(ones(2,3)*ones(3,2)))')) {
        $source | Set-Content invalid.zw -Encoding ascii
        $result = & $compiler invalid.zw
        if ($LASTEXITCODE -ne 1 -or $result -notmatch 'Invalid array') { throw "Expected bounds error for $source" }
    }
    $counts = & $compiler "$root\chess\perft.zw"
    if ($LASTEXITCODE -or ($counts -join '|') -cne 'chess loaded|20|400|8902') { throw "Wrong opening counts $counts" }
    $game = & $compiler "$root\chess\ui.zw"
    $moves = @($game -match '^move: ')
    if ($LASTEXITCODE -or !$moves.Count -or ($moves.Count -ne 200 -and $game[-1] -ne 'no valid moves. game over.')) {
        throw "Incomplete game after $($moves.Count) moves"
    }
    Write-Output "Matrix and chess checks passed. Opening counts 20, 400, 8902. Game length $($moves.Count) plies."
} finally {
    Pop-Location
}
