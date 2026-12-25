$ErrorActionPreference='Stop'
$folder="$PSScriptRoot\..\target\gpu-timing"
$stock=Get-Content "$folder\stock.txt"
$profile=Get-Content "$folder\profiled.txt"
if ($stock.Count -ne 97 -or $profile.Count -ne 217 -or $stock[0] -ne $profile[0]) {
    throw "Unexpected sample count or device. Stock $($stock.Count), profiled $($profile.Count)"
}
$stock[0]
$cases='1024','65536','65536 x 16'
$checks=61317,3924288,63405440
$rows=foreach ($i in 0..23) {
    $case=[math]::Floor($i/8)
    $s=1+$i*4
    $p=1+$i*9
    if ([int]$stock[$s+2] -or [int]$profile[$p+7] -or [double]$stock[$s+3] -ne $checks[$case] -or [double]$profile[$p+8] -ne $checks[$case]) {
        throw "Unexpected result at $i"
    }
    [pscustomobject]@{
        Workload=$cases[$case]; Sample=$i%8; CpuMs=[double]$stock[$s]; GpuMs=[double]$stock[$s+1]
        SetupMs=[double]$profile[$p]; KernelSetupMs=[double]$profile[$p+1]; UploadMs=[double]$profile[$p+2]
        KernelMs=[double]$profile[$p+3]; ReadMs=[double]$profile[$p+4]; Checksum=$checks[$case]
    }
}
$rows | Export-Csv "$folder\samples.csv" -NoTypeInformation
foreach ($case in $cases) {
    $selected=@($rows | Where-Object { $_.Workload -eq $case -and $_.Sample -gt 0 })
    $median=[ordered]@{ Workload=$case }
    foreach ($key in 'CpuMs','GpuMs','SetupMs','KernelSetupMs','UploadMs','KernelMs','ReadMs') {
        $median[$key]=@($selected.$key | Sort-Object)[3]
    }
    $median.Speedup=$median.CpuMs/$median.GpuMs
    [pscustomobject]$median | Format-List
}
