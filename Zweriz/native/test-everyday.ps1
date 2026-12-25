param([string]$Executable=(Get-Command zweriz.exe -ErrorAction Stop).Source)
$ErrorActionPreference='Stop'
$tool=(Resolve-Path -LiteralPath $Executable).Path
$root=Split-Path -Parent $PSScriptRoot
$dir=New-Item -ItemType Directory -Path "$root/target/windows/everyday-$([guid]::NewGuid())"
$previous=$env:ZWERIZ_TEST_VALUE
Push-Location $dir
try {
    @'
name=input("Name? ")
assert(name=="Harry")
assert(io.read()=="second")
assert(io.read()=="")
assert(io.eof())
assert(io.read("absent.txt")=="")
assert(not io.ok())
assert(not io.write("absent/path.txt","oops"))
assert(io.write("試し.txt","Hello"))
assert(io.append("試し.txt"," Zoë"))
assert(io.exists("試し.txt"))
assert(file.read("試し.txt")=="Hello Zoë")
assert(io.ok())
assert(file.write("試し.txt",""))
assert(file.exists("試し.txt"))
assert(io.read("試し.txt")=="")
assert(io.ok())
assert(file.append("試し.txt","abc"))
assert(io.delete("試し.txt"))
assert(not io.exists("試し.txt"))
assert(io.read("large.txt")=="")
assert(not io.ok())
assert(io.read("binary.txt")=="")
assert(not io.ok())
assert(io.read("invalid.txt")=="")
assert(not io.ok())
assert(string.len(io.read("limit.txt"))==4095)
assert(io.ok())
assert(string.trim("  abc ")=="abc")
assert(string.to_lower("HI")=="hi")
assert(string.to_upper("café")=="CAFÉ")
assert(string.contains("Hello","ell"))
assert(not string.contains("a","aa"))
assert(string.find("ABCABC","BC")==1)
assert(string.len("Zoë")==4)
assert(string.parse_num(" -2.5e1 ")==-25)
assert(io.ok())
assert(string.parse_num("3x")==0)
assert(not io.ok())
assert(string.char_code_at("a😀",1)==128512)
assert(string.from_char_code(128512)=="😀")
parts=split("a,,b,",",")
assert(len(parts)==4)
assert(parts[0]=="a" and parts[1]=="")
assert(string.len(parts[2])==1)
assert(string.join(parts,"-")=="a--b-")
assert(string.split("red green"," ")[1]=="green")
assert(string.replace("one-two-one","one","1")=="1-two-1")
assert(string.replace("aaaa","aa","z")=="zz")
assert(math.floor(-1.5)==-2 and math.ceil(-1.5)==-1)
assert(math.round(-1.5)==-2 and math.pow(2,4)==16)
original=[1,2]
copy=array.push(original,3)
assert(len(original)==2 and len(copy)==3)
assert(sum(array.pop(copy))==3)
assert(sum(array.concat(original,copy))==9)
shape=array.shape(ones(2,3))
assert(shape[0]==2 and shape[1]==3)
assert(os.env("ZWERIZ_TEST_VALUE")=="visible")
print("passed")
'@ | Set-Content suite.zw -Encoding utf8
    [IO.File]::WriteAllText("$dir/large.txt",('a'*4096))
    [IO.File]::WriteAllText("$dir/limit.txt",('a'*4095))
    [IO.File]::WriteAllBytes("$dir/binary.txt",[byte[]](65,0,66))
    [IO.File]::WriteAllBytes("$dir/invalid.txt",[byte[]](255))
    $env:ZWERIZ_TEST_VALUE='visible'
    foreach ($mode in 'release','no-opt') {
        & $tool build suite.zw "--$mode" -o "$mode.exe"
        if ($LASTEXITCODE) { throw "Build failed $mode" }
        $output="Harry`n  second  " | & ".\$mode.exe"
        if ($LASTEXITCODE -or ($output -join '|') -ne 'Name? passed') { throw "Everyday $mode $output" }
    }
    'os.exit(17)' | Set-Content exit.zw
    & $tool exit.zw
    if ($LASTEXITCODE -ne 17) { throw 'Exit code did not propagate' }
    & $tool build "$root/examples/shopping.zw" -o shopping.exe
    if ($LASTEXITCODE) { throw 'Shopping demo failed to build' }
    foreach ($item in 'Apples','Milk','') {
        $lines=$item | & .\shopping.exe
        if ($LASTEXITCODE) { throw "Shopping demo failed $lines" }
    }
    if ($lines -notcontains '- Apples' -or $lines -notcontains '- Milk' -or
        [IO.File]::ReadAllText("$dir/shopping.txt") -cne "Apples`nMilk`n") { throw "Persistence mismatch $lines" }
    Write-Output 'Console, UTF-8 files, strings, arrays, math, environment and shopping list passed'
} finally {
    $env:ZWERIZ_TEST_VALUE=$previous
    Pop-Location
}
