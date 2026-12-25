# PowerShell orchestrates files and checks results. zw32 emits both images.
param([string]$Source = "$PSScriptRoot\native\demo.zw")
$ErrorActionPreference = 'Stop'
$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$seed = Join-Path $PSScriptRoot 'bootstrap\zw32.exe'
$out = [IO.Directory]::CreateDirectory("$PSScriptRoot\target\zw32").FullName
$prelude = [IO.File]::ReadAllText("$PSScriptRoot\native\prelude.zw") + [char]10
$scanner = [IO.File]::ReadAllText("$PSScriptRoot\native\compiler.zw")
$boundary = $scanner.IndexOf('fn copy_token()', [StringComparison]::Ordinal)
if ($boundary -lt 0) { throw 'Missing scanner boundary' }
$compiler = $scanner.Substring(0,$boundary) + [IO.File]::ReadAllText("$PSScriptRoot\native\pe32.zw") +
    [char]10 + [IO.File]::ReadAllText("$PSScriptRoot\native\x86.zw")

function Invoke-ZwerizCompiler([string]$Tool,[string]$Text,[string]$OutputFile) {
    $inputBytes = [Text.Encoding]::UTF8.GetBytes($Text)
    $process = [Diagnostics.Process]::new()
    $process.StartInfo.FileName = $Tool
    $process.StartInfo.UseShellExecute = $false
    $process.StartInfo.CreateNoWindow = $true
    $process.StartInfo.RedirectStandardInput = $true
    $process.StartInfo.RedirectStandardOutput = $true
    $image = [IO.MemoryStream]::new()
    try {
        [void]$process.Start()
        $read = $process.StandardOutput.BaseStream.CopyToAsync($image)
        $process.StandardInput.BaseStream.Write($inputBytes,0,$inputBytes.Length)
        $process.StandardInput.Close()
        $process.WaitForExit()
        $read.GetAwaiter().GetResult() | Out-Null
        if ($process.ExitCode -ne 0 -or $image.Length -lt 100) {
            throw "Compilation failed for $OutputFile. Check integer subset syntax."
        }
        [IO.File]::WriteAllBytes($OutputFile,$image.ToArray())
    } finally {
        $process.Dispose()
        $image.Dispose()
    }
}

$stage1 = "$out\stage1.exe"
$stage2 = "$out\zw32.exe"
Invoke-ZwerizCompiler $seed ('!' + $prelude + $compiler) $stage1
Invoke-ZwerizCompiler $stage1 ('!' + $prelude + $compiler) $stage2
if ((Get-FileHash $stage1).Hash -ne (Get-FileHash $stage2).Hash) { throw 'Windows bootstrap mismatch' }
if ((Get-FileHash $stage2).Hash -ne (Get-FileHash $seed).Hash) { Write-Warning 'Rebuilt compiler differs from original seed' }
Invoke-ZwerizCompiler $stage2 ($prelude + $compiler) "$out\compiler.elf"
$program = $prelude + [IO.File]::ReadAllText($sourcePath)
Invoke-ZwerizCompiler $stage2 ('!' + $program) "$out\program.exe"
Invoke-ZwerizCompiler $stage2 $program "$out\program.elf"
foreach ($name in 'compiler.elf','program.elf') {
    $bytes = [IO.File]::ReadAllBytes("$out\$name")
    if ([BitConverter]::ToUInt32($bytes,0) -ne 0x464c457f -or
        [BitConverter]::ToUInt32($bytes,84) -ne 0x1badb002 -or
        [BitConverter]::ToUInt32($bytes,68) -ne $bytes.Length) {throw "Invalid $name"}
}
if (!$PSBoundParameters.ContainsKey('Source')) {
    $lines = & "$out\program.exe"
    if ($LASTEXITCODE -or ($lines -join '|') -cne 'Zweriz online|42|720') {throw "Demo failed: $lines"}
    $lines
}
Write-Output "Bootstrap passed. Images in $out"
