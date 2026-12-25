# Build with the checked-in PE32 seed, then use only the new x64 compiler.
param([switch]$SourceOnly)
$ErrorActionPreference = 'Stop'
$seed = "$PSScriptRoot\bootstrap\zw32.exe"
if ((Get-FileHash -LiteralPath $seed).Hash -ne '5ED21E06B6D090455D7BBA41B32751AAFCD6F0E977A565F518F930E4559B08BF') {
    throw 'Unexpected bootstrap seed'
}
$out = [IO.Directory]::CreateDirectory("$PSScriptRoot\target\amd64").FullName
$scanner = [IO.File]::ReadAllText("$PSScriptRoot\native\compiler.zw")
$scanner = $scanner.Substring(0,$scanner.IndexOf('fn copy_token()', [StringComparison]::Ordinal))
# The x64 driver supplies a source-aware need(). Keep the original
# scanner intact in the embedded freestanding compiler source.
$compiler = "#word32" + [char]10 + $scanner.Substring(0,$scanner.IndexOf('fn need(s)', [StringComparison]::Ordinal))
# Link the existing 32-bit emitter with a separate namespace. Its driver
# consumes the CLI's input buffer, leaving the ELF bytes there for save().
$x86 = [IO.File]::ReadAllText("$PSScriptRoot\native\x86.zw")
$pe32 = [IO.File]::ReadAllText("$PSScriptRoot\native\pe32.zw")
$elfSource = $scanner + $pe32 + [char]10 + $x86
$elfParts = $pe32 + [char]10 + $x86.Substring($x86.IndexOf('fn slot('))
$elfParts = $elfParts.Substring(0,$elfParts.IndexOf('fn assemble()')) +
    "fn assemble() {" + [char]10 + $elfParts.Substring($elfParts.LastIndexOf('    set(0, 1024)'))
$elfParts = $elfParts.Substring(0,$elfParts.LastIndexOf('    i = 0')) + "}" + [char]10
$symbols = [regex]::Matches($elfParts,'fn (\w+)\(') | ForEach-Object { $_.Groups[1].Value }
$compiler += $elfParts -creplace ('\b(' + ($symbols -join '|') + ')\('),'elf_$1('
$compiler += 'fn elf_source() {' + [char]10
foreach ($line in ($elfSource -split '\r?\n')) {
    if ($line.Contains('~')) { throw 'Reserved character in embedded ELF source' }
    $compiler += '    elfline("' + $line.Replace('"','~') + '")' + [char]10
}
$compiler += '}' + [char]10
foreach ($part in 'pe64','amd64','values','ir','optimize','devices','compute','ffi','program','cli') {
    $compiler += [char]10 + [IO.File]::ReadAllText("$PSScriptRoot\native\$part.zw")
}
$library = "fn matrix_library() {`n"
foreach ($line in [IO.File]::ReadAllLines("$PSScriptRoot\native\matrix.zw")) {
    $library += '    line("' + $line + '")' + [char]10
}
$library += "}`nfn gui_library() {`n"
foreach ($line in [IO.File]::ReadAllLines("$PSScriptRoot\stdlib\gui.zw")) {
    if ($line.Contains('~')) { throw 'Reserved character in module' }
    $library += '    elfline("' + $line.Replace('"','~') + '")' + [char]10
}
foreach ($module in 'everyday','collections','numerics','neural','network','system') {
    $library += "}`nfn ${module}_library() {`n"
    foreach ($line in [IO.File]::ReadAllLines("$PSScriptRoot\stdlib\$module.zw")) {
        if ($line.Contains('~')) { throw 'Reserved character in module' }
        if ($line.Trim() -and !$line.TrimStart().StartsWith('#')) {
            $library += 'elfline("' + $line.Trim().Replace('"','~') + '")' + [char]10
        }
    }
}
$compiler = $compiler.Replace('fn main() {', $library + "}`nfn main() {")
# Keep the seed's source limit. Preserve the dialect marker and embedded
# strings, removing only whole comment lines and leading indentation.
$compiler = $compiler -replace '(?m)^[ \t]*# .*(\n|$)','' -replace '(?m)^[ \t]+',''
$prelude = [IO.File]::ReadAllText("$PSScriptRoot\native\prelude.zw") + [char]10
[IO.File]::WriteAllText("$out\compiler.zw",$compiler)
if ($SourceOnly) { return }
[IO.File]::WriteAllText("$out\seed-input.zw",'!' + $prelude + $compiler)

function Invoke-BootstrapStage($exe,$inputFile,$outputFile) {
    $p = Start-Process -FilePath $exe -RedirectStandardInput $inputFile -RedirectStandardOutput $outputFile -WindowStyle Hidden -Wait -PassThru
    if ($p.ExitCode) { throw "Stage failed: $exe ($($p.ExitCode))" }
}
Invoke-BootstrapStage $seed "$out\seed-input.zw" "$out\cross.exe"
Invoke-BootstrapStage "$out\cross.exe" "$out\compiler.zw" "$out\stage1.exe"
foreach ($stage in 'stage2','zweriz') {
    $tool = if ($stage -eq 'stage2') { 'stage1' } else { 'stage2' }
    $dest = "$out\$stage.exe"
    & "$out\$tool.exe" build "$out\compiler.zw" -o $dest
    if ($LASTEXITCODE) { throw "$tool failed: $LASTEXITCODE" }
    if ((Get-FileHash "$out\$stage.exe").Hash -ne (Get-FileHash "$out\stage1.exe").Hash) { throw "$stage differs" }
}
$demo = & "$out\zweriz.exe" "$PSScriptRoot\native\demo.zw"
if ($LASTEXITCODE -or ($demo -join '|') -cne 'Zweriz online|42|720') {throw "Demo failed: $demo"}
Get-FileHash "$out\zweriz.exe" | Format-List Hash,Path
