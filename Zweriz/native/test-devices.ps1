param([string]$Executable = (Get-Command zweriz.exe -ErrorAction Stop).Source, [switch]$GPU)
$ErrorActionPreference='Stop'
$compiler=(Resolve-Path -LiteralPath $Executable).Path
$folder=New-Item -ItemType Directory -Path "$PSScriptRoot\..\target\windows\devices-$([guid]::NewGuid())"
Push-Location $folder
try {
    @'
fn readword(b: buffer) { return mem.load32(b,1) }
fn make_grid() { return ones(3,5) }
fn scale_grid(m: matrix) { return m*2 }
print(sum(scale_grid(make_grid())+make_grid()))
b=mem.alloc(5)
mem.store8(b,0,255)
mem.store32(b,1,305419896)
print(mem.size(b))
print(mem.load8(b,0))
print(mem.load8(b,1))
print(mem.load8(b,4))
print(readword(b))
a=ones(1,5)
a[0,4]=6
v=ones(1,5)
v[0,1]=2
print(sum(a+v))
print(sum(a-v))
print(sum(a*v))
print(sum(a/v))
print(sum(a+2))
print(sum(a-2))
print(sum(a*3))
print(sum(a/2))
print(sum(ones(0,2)*ones(0,2)))
'@ | Set-Content arrays.zw -Encoding ascii
    foreach ($mode in 'release','no-opt') {
        & $compiler build arrays.zw "--$mode" -o "$mode.exe"
        if ($LASTEXITCODE) { throw "Failed build $mode" }
        $actual=& ".\$mode.exe"
        if ($LASTEXITCODE -or ($actual -join '|') -ne '45|5|255|120|18|305419896|16|4|11|9.5|20|0|30|5|0') { throw "Array regression $mode $actual" }
        $hex=[Convert]::ToHexString([IO.File]::ReadAllBytes("$folder\$mode.exe"))
        if ($hex.Contains('660F59C166410F11') -ne ($mode -eq 'release')) { throw 'Unexpected SIMD lowering' }
    }
    foreach ($bad in 'mem.load8(b,5)','mem.store8(b,0,256)','mem.store32(b,2,1)','mem.load32(b,-1)','mem.store32(b,0,1.5)') {
        $source="memory-$([guid]::NewGuid()).zw"
        "b=mem.alloc(5) $bad" | Set-Content $source -Encoding ascii
        $output=& $compiler $source
        if ($LASTEXITCODE -ne 1 -or $output -notcontains 'Invalid array') { throw "Expected memory rejection $bad" }
    }
    foreach ($bad in 'GPU { break }','GPU { c=unknown+2 }','a=[1] GPU { c=unknown(a) }') {
        $source="syntax-$([guid]::NewGuid()).zw"
        $bad | Set-Content $source -Encoding ascii
        $output=& $compiler build $source
        if (!$LASTEXITCODE -or (Test-Path ([IO.Path]::ChangeExtension($source,'exe')))) { throw "Expected compiler rejection $bad" }
        if ($bad.Contains('unknown(a)') -and $output -notcontains 'GPU helper unknown') { throw "Missing helper name $output" }
    }
    Write-Output 'Memory, SIMD and GPU syntax checks passed'
    if ($GPU) {
        & $compiler build "$PSScriptRoot\..\benchmarks\gpu.zw" -o compute.exe
        if ($LASTEXITCODE) { throw 'GPU compilation failed' }
        $hex=[Convert]::ToHexString([IO.File]::ReadAllBytes("$folder\compute.exe"))
        if ([regex]::Matches($hex,'0302230700000100').Count -ne 1) { throw 'Expected one embedded SPIR-V module' }
        $result=.\compute.exe
        if ($LASTEXITCODE -or $result[1] -ne 'Checked 65537 elements' -or $result[2] -ne 'Mismatches 0') { throw "Device mismatch $result" }
        $result
        @'
fn square(x) { return x*x }
fn diff(x,y) { return x-y }
fn run(a,b) -> array {
    GPU { return diff(a,square(b)) }
}
a=[10,20,30]
b=[2,3,4]
out=run(a,b)
GPU { next=-out+0.5; back=next*2 }
print(out[0]) print(out[1]) print(out[2])
print(sum(back))
print(sum(a))
z=zeros(0)
GPU { empty=z+1 }
print(len(empty))
'@ | Set-Content helper.zw -Encoding ascii
        $actual=& $compiler helper.zw
        if ($LASTEXITCODE -or ($actual -join '|') -ne '6|11|14|-59|60|0') { throw "GPU helper failed $actual" }
        'a=ones(2,3) b=ones(3,2) GPU { bad=a+b }' | Set-Content shape.zw -Encoding ascii
        $actual=& $compiler shape.zw
        if ($LASTEXITCODE -ne 1 -or $actual -notcontains 'Invalid array') { throw 'Expected GPU shape rejection' }
        Write-Output 'GPU functions, fusion and shape checks passed'
        $control=& $compiler "$PSScriptRoot\..\benchmarks\control.zw"
        if ($LASTEXITCODE -or ($control[1..3] -join '|') -ne 'Parallel mismatches 0|61317|61317') { throw "Control regression $control" }
        @'
# A two-counter machine. Each triple is (opcode, register, jump target).
# 1 increments and jumps, 2 decrements or jumps on zero, 0 halts.
fn run(code,regs) {
    ip=0
    while true {
        op=code[ip]
        if op==0 { break }
        r=code[ip+1]
        if op==1 { regs[r]+=1 ip=code[ip+2] continue }
        else {
            if regs[r]==0 {
                ip=code[ip+2]
                continue
            }
            regs[r]-=1
        }
        ip+=3
    }
    return regs[1]
}
code=[2,0,6,1,1,0,0,0,0]
# Transfer five counts to the second register and stop.
regs=[5,0]
GPU { result=run(code,regs) }
print(result) print(regs[0]) print(regs[1])
a=[2,4,6,8]
GPU {
    out=zeros(len(a))
    for i=0 to len(a) { out[i]=a[i]*2+i }
}
print(sum(out)) print(i)
GPU {
    m=zeros(2,3)
    for r=0 to 2 {
        for c=0 to 3 { m[r,c]=r*3+c }
    }
    if false and a[999]>0 { m[0,0]=100 }
}
print(sum(m))
'@ | Set-Content flow.zw -Encoding ascii
        foreach ($mode in 'release','no-opt') {
            & $compiler build flow.zw "--$mode" -o "flow-$mode.exe"
            if ($LASTEXITCODE) { throw "GPU flow compile failed $mode" }
            $flow=& ".\flow-$mode.exe"
            if ($LASTEXITCODE -or ($flow -join '|') -ne '5|0|5|46|4|15') { throw "GPU flow failed $mode $flow" }
        }
        foreach ($bad in 'a=[1] GPU { a[1]=2 }','a=[1,2] b=zeros(1) GPU { for i=0 to len(a) { b[i]=a[i] } }') {
            $source="range-$([guid]::NewGuid()).zw"
            $bad | Set-Content $source -Encoding ascii
            $actual=& $compiler $source
            if ($LASTEXITCODE -ne 1 -or $actual -notcontains 'Invalid array') { throw "Expected GPU range rejection $bad" }
        }
        Write-Output 'GPU control flow and indexing passed'
        'print(gpu.platforms()) print(gpu.devices(0)) gpu.select(0,0) print(gpu.name()) a=[3,4] GPU { q=dot(a,a) } print(q)' | Set-Content select.zw -Encoding ascii
        $selected=& $compiler select.zw
        if ($LASTEXITCODE -or [int]$selected[0] -lt 1 -or [int]$selected[1] -lt 1 -or !$selected[2] -or $selected[3] -ne '25') { throw "Device selection failed $selected" }
        foreach ($bad in 'gpu.select(999,0)','gpu.select(0,999)','print(gpu.name()) gpu.select(0,0)') {
            $source="device-$([guid]::NewGuid()).zw"
            $bad | Set-Content $source -Encoding ascii
            $message=& $compiler $source
            if ($LASTEXITCODE -ne 1 -or !($message -match 'GPU error')) { throw "Unexpected device result $message" }
        }
        foreach ($mode in 'release','no-opt') {
            & $compiler build "$PSScriptRoot\..\benchmarks\gpu-parallel.zw" "--$mode" -o "parallel-$mode.exe"
            if ($LASTEXITCODE) { throw "Parallel build failed $mode" }
            $rows=& ".\parallel-$mode.exe"
            $items=if ($mode -eq 'release') { 391 } else { 1 }
            if ($LASTEXITCODE -or ($rows -join ',') -ne "0,0,0,0,0,0,0,0,0,60,$items,17,23,0,1,30,0,9,30,2,5,20") { throw "Parallel regression $mode $rows" }
        }
        foreach ($bad in 'a=zeros(0) GPU { v=min(a) }','a=zeros(0) GPU { v=max(a) }','a=ones(2,3) b=ones(3,2) GPU { v=dot(a,b) }','a=ones(2,3) GPU { for r=0 to 3 { for c=0 to 2 { a[r,c]=1 } } }','a=ones(2,3) GPU { for r=0 to 1 { for c=0 to 4 { a[r,c]=1 } } }') {
            $source="parallel-$([guid]::NewGuid()).zw"
            $bad | Set-Content $source -Encoding ascii
            $message=& $compiler $source
            if ($LASTEXITCODE -ne 1 -or $message -notcontains 'Invalid array') { throw "Unexpected parallel bounds result $message" }
        }
        $numeric=& $compiler test "$PSScriptRoot\..\benchmarks\gpu-tests.zw"
        if ($LASTEXITCODE -or $numeric[-1] -ne 'Tests passed: 3') { throw "GPU numeric checks failed $numeric" }
        $comparison=& $compiler "$PSScriptRoot\..\chess\compare.zw"
        if ($LASTEXITCODE -or ($comparison -join ',') -ne 'chess loaded,3177,0,800') { throw "Chess comparison failed $comparison" }
        $positions=& $compiler test "$PSScriptRoot\..\chess\heuristics_tests.zw"
        if ($LASTEXITCODE -or $positions[-1] -ne 'Tests passed: 1') { throw "Positional score regression $positions" }
        Write-Output 'Selection, reductions, rectangular loops and 3,177 GPU chess scores passed'
    }
} finally { Pop-Location }
