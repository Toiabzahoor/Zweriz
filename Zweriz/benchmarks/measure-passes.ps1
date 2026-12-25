param([string]$Executable=(Get-Command zweriz.exe -ErrorAction Stop).Source)
$ErrorActionPreference='Stop'
$compiler=(Resolve-Path -LiteralPath $Executable).Path
$folder=New-Item -ItemType Directory -Path "$PSScriptRoot\..\target\windows\passes-$([guid]::NewGuid())"
# Each comparison changes a single switch. Inputs and validation are outside
# the timer. Alternate process order and discard each process's first sample.
$cases=[ordered]@{
    regalloc=@('for i=0 to n { x+=step }',1048576)
    inline=@('for i=0 to n { x=inc(x) }',524288)
    fold=@('for i=0 to n { x+=(2+3*4) }',7340032)
    'load-fusion'=@('for i=0 to n { x+=(step+step) }',2097152)
    unroll=@('for i=0 to 128 { x+=sum(a) }',1048576)
    simd=@('for i=0 to 64 { scratch { v=m*2 x+=sum(v) } }',1048576)
}
$rows=[Collections.Generic.List[object]]::new()
Push-Location $folder
try {
    foreach ($pass in $cases.Keys) {
        $body=$cases[$pass][0]
        $expected=$cases[$pass][1]
        @"
fn inc(x) { return x+1 }
a=ones(8192)
m=ones(128,64)
n=524288
step=2
for sample=0 to 8 {
    x=0
    start=time.now()
    $body
    elapsed=time.now()-start
    assert(x==$expected)
    print(elapsed*1000)
}
"@ | Set-Content "$pass.zw" -Encoding ascii
        $modes=@('release',"no-$pass")
        foreach ($mode in $modes) {
            & $compiler build "$pass.zw" "--$mode" -o "$pass-$mode.exe"
            if ($LASTEXITCODE) { throw "Failed build $pass $mode" }
        }
        if ((Get-FileHash "$pass-release.exe").Hash -eq (Get-FileHash "$pass-no-$pass.exe").Hash) { throw "No code difference for $pass" }
        foreach ($round in 1,2) {
            foreach ($mode in $modes) {
                $values=& ".\$pass-$mode.exe"
                if ($LASTEXITCODE -or $values.Count -ne 8) { throw "Bad result $pass $mode $values" }
                foreach ($i in 0..7) {
                    $rows.Add([pscustomobject]@{Pass=$pass;Mode=$mode;Round=$round;Sample=$i;Milliseconds=[double]$values[$i];Checksum=$expected})
                }
            }
            [array]::Reverse($modes)
        }
        $medians=foreach ($mode in $modes) {
            $sorted=@($rows | Where-Object { $_.Pass -eq $pass -and $_.Mode -eq $mode -and $_.Sample } | Select-Object -ExpandProperty Milliseconds | Sort-Object)
            ($sorted[6]+$sorted[7])/2
        }
        [pscustomobject]@{Pass=$pass;ReleaseMs=$medians[0];DisabledMs=$medians[1];Ratio=$medians[1]/$medians[0]}
    }
    # Dead statements never execute, so compare executable size.
    ('fn early(x) { return x ' + ('print(123) '*200) + '} print(early(7))') | Set-Content dead.zw -Encoding ascii
    foreach ($mode in 'release','no-dce') {
        & $compiler build dead.zw "--$mode" -o "dead-$mode.exe"
        if ($LASTEXITCODE) { throw "Dead code build failed $mode" }
        $actual=& ".\dead-$mode.exe"
        if ($LASTEXITCODE -or $actual -ne '7') { throw "Dead code regression $mode" }
        Write-Host "DCE $mode $((Get-Item "dead-$mode.exe").Length) bytes"
    }
    if ((Get-Item dead-release.exe).Length -ge (Get-Item dead-no-dce.exe).Length) { throw 'Expected smaller release executable' }
    $rows | Export-Csv "$PSScriptRoot\results\passes.csv"
} finally { Pop-Location }
