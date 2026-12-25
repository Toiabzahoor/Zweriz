# Optional comparison inputs are external. No external compiler is needed
# for the two native Zweriz runs. Timings are milliseconds.
param([string]$Compiler = (Get-Command zweriz.exe).Source, [string]$References)
$ErrorActionPreference = 'Stop'
$Compiler = (Resolve-Path -LiteralPath $Compiler).Path
$folder = [IO.Directory]::CreateTempSubdirectory('zw-speed-').FullName
$source = "$PSScriptRoot\speed.zw"
$results = [IO.Directory]::CreateDirectory("$PSScriptRoot\..\target\timings").FullName
$tools = @('native','baseline')
if ($References) { $tools += 'gcc','rust' }
function Get-Median([double[]]$Data) {
    $ordered = @($Data | Sort-Object)
    $half = [math]::Floor($ordered.Length / 2)
    if ($ordered.Length % 2) { return $ordered[$half] }
    return ($ordered[$half-1]+$ordered[$half])/2
}
$build = @{}
$empty = "$folder\empty.zw"
[IO.File]::WriteAllText($empty,'')
& $Compiler build $empty
if ($LASTEXITCODE) { throw 'Empty compilation failed' }
foreach ($name in $tools) {
    $exe = "$folder\$name.exe"
    $watch = [Diagnostics.Stopwatch]::StartNew()
    switch ($name) {
        native { & $Compiler build $source --release -o $exe }
        baseline { & $Compiler build $source --no-opt -o $exe }
        gcc { & gcc -O3 -ffp-contract=off "$References\speed.c" -o $exe }
        rust { & rustc -C opt-level=3 "$References\speed.rs" -o $exe }
    }
    $watch.Stop()
    if ($LASTEXITCODE) { throw "Build failed for $name" }
    $build[$name] = $watch.Elapsed.TotalMilliseconds
}
$launch = foreach ($i in 0..7) {
    foreach ($name in $tools) {
        $exe = "$folder\$name.exe"
        $arguments = @('empty')
        if ($name -in 'native','baseline') { $exe = "$folder\empty.exe"; $arguments = @() }
        $watch = [Diagnostics.Stopwatch]::StartNew()
        & $exe @arguments
        $watch.Stop()
        if ($LASTEXITCODE) { throw "Launch failed for $name" }
        [pscustomobject]@{ Tool=$name; Sample=$i; StartupMs=$watch.Elapsed.TotalMilliseconds }
    }
}
$rows = foreach ($round in 0..1) {
    $order = $tools.Clone()
    if ($round) { [array]::Reverse($order) }
    foreach ($name in $order) {
        $data = & "$folder\$name.exe"
        if ($LASTEXITCODE -or $data.Count -ne 32) { throw "Invalid output from $name" }
        for ($i=0; $i -lt 32; $i+=4) {
            $x = [double]$data[$i+1]
            $y = [double]$data[$i+3]
            if (![double]::IsFinite($x) -or [math]::Abs($x-2476.1472605675231) -gt 1e-7 -or $y -ne 8388864) {
                throw "Checksum mismatch from $name"
            }
            [pscustomobject]@{ Tool=$name; Round=$round; Sample=$i/4; ScalarMs=1000*[double]$data[$i]
                ScalarResult=$x; SumMs=1000*[double]$data[$i+2]; SumResult=$y }
        }
    }
}
$rows | Export-Csv "$results\workloads.csv" -NoTypeInformation
$launch | Export-Csv "$results\startup.csv" -NoTypeInformation
$summary = foreach ($name in $tools) {
    $r = @($rows | Where-Object { $_.Tool -eq $name -and $_.Sample -gt 0 })
    $s = @($launch | Where-Object { $_.Tool -eq $name -and $_.Sample -gt 0 })
    [pscustomobject]@{ Tool=$name; BuildMs=$build[$name]; StartupMs=(Get-Median $s.StartupMs)
        ScalarMs=(Get-Median $r.ScalarMs); SumMs=(Get-Median $r.SumMs) }
}
$summary | Export-Csv "$results\summary.csv" -NoTypeInformation
$summary | Format-List
foreach ($name in $tools + 'empty') { Remove-Item -LiteralPath "$folder\$name.exe" }
Remove-Item -LiteralPath $empty
if (!(Get-ChildItem -LiteralPath $folder -Force)) { Remove-Item -LiteralPath $folder }
