param([string]$Executable = (Get-Command zweriz.exe -ErrorAction Stop).Source)
$ErrorActionPreference='Stop'
$compiler=(Resolve-Path -LiteralPath $Executable).Path
$folder=New-Item -ItemType Directory -Path "$PSScriptRoot\..\target\windows\cache-$([guid]::NewGuid())"
Push-Location $folder
try {
    @'
fn square(x) { return x*x }
fn run(a) {
    GPU { result=square(a) }
    return sum(result)
}
fn choose(a) {
    GPU auto { out=square(a) }
    return sum(out)
}
fn overlap(a) {
    GPU async { value=square(a) }
    total=0
    for i=0 to len(a) { total+=a[i] }
    gpu.wait()
    return sum(value)+total
}
print(choose([3,4]))
print(gpu.contexts())
print(gpu.builds())
small=[2,3]
print(run(small))
small[0]=4
print(run(small))
print(gpu.allocations())
print(choose(ones(1024)))
print(choose(ones(16384)))
print(overlap([1,2,3]))
print(overlap(zeros(0)))
print(gpu.contexts())
print(gpu.builds())
print(gpu.allocations())
print(gpu.dispatches())
print(gpu.cpu_maps())
GPU { z=small-2 }
print(sum(z))
print(gpu.builds())
'@ | Set-Content cache.zw -Encoding ascii
    $rows=& $compiler cache.zw
    if ($LASTEXITCODE -or ($rows -join ',') -ne '25,0,0,13,25,1,1024,16384,20,0,1,1,2,5,1,3,2') {
        throw "Cache or scheduling mismatch $rows"
    }
    @'
fn square(x) { return x*x }
fn lift(m: matrix) { GPU { return m+1 } }
a=ones(3,5)
a[2,4]=3
original=a
GPU { a=a+1; a=square(a) }
GPU { a=a-1 }
print(a[2,4])
print(sum(a))
print(sum(original))
print(gpu.dispatches())
print(gpu.uploads())
print(gpu.downloads())
a[0,0]=5
GPU { b=a*2; b=b+original; b=b*3 }
print(sum(b))
print(sum(a))
z=zeros(0)
GPU { z=z+1; z=z*2 }
print(len(z))
print(sum(lift(original)*2))
print(gpu.dispatches())
print(gpu.uploads())
print(gpu.downloads())
'@ | Set-Content resident.zw -Encoding ascii
    foreach ($mode in 'release','no-opt') {
        & $compiler build resident.zw "--$mode" -o resident.exe
        if ($LASTEXITCODE) { throw "Resident build failed $mode" }
        $rows=& .\resident.exe
        if ($LASTEXITCODE -or ($rows -join ',') -ne '15,57,17,3,1,1,405,59,0,64,7,4,4') {
            throw "Resident map mismatch $mode $rows"
        }
    }
    @'
fn twice(x) { return x*2 }
a=ones(3,5)
a[2,4]=4
alias=a
GPU { b=a+1; c=twice(b) }
GPU { d=b+c; b=d-a }
print(sum(a))
print(sum(b))
print(sum(c))
print(sum(d))
print(b[2,4])
print(gpu.dispatches())
print(gpu.uploads())
print(gpu.downloads())
b[2,4]=0
factor=3
GPU { a=b*2; e=a+factor; f=e+a }
print(sum(a))
print(sum(alias))
print(sum(e))
print(sum(f))
z=zeros(0)
GPU { p=z+1; q=p+2 }
print(len(p))
print(len(q))
GPU { left=a+alias; right=alias*2; joined=left+right }
print(sum(left))
print(sum(right))
print(sum(joined))
other=ones(2)
GPU { first=a+1; second=other+2 }
print(sum(first))
print(sum(second))
print(gpu.dispatches())
print(gpu.uploads())
print(gpu.downloads())
'@ | Set-Content multi.zw -Encoding ascii
    foreach ($mode in 'release','no-opt') {
        & $compiler build multi.zw "--$mode" -o multi.exe
        if ($LASTEXITCODE) { throw "Multi-array build failed $mode" }
        $rows=& .\multi.exe
        if ($LASTEXITCODE -or ($rows -join ',') -ne '18,81,66,99,11,4,1,1,140,18,185,325,0,0,158,36,194,155,6,12,5,5') {
            throw "Multi-array map mismatch $mode $rows"
        }
    }
    @'
fn pipeline(a: matrix,other: array) {
    total=4
    GPU { b=a+1 }
    first=gpu.dispatches()
    before=gpu.downloads()
    total+=sum(other)
    GPU { c=b*2 }
    second=gpu.dispatches()
    total=(total+len(other))*2
    GPU { d=c+b }
    print(first)
    print(before)
    print(second)
    print(total)
    print(sum(b))
    print(sum(c))
    print(sum(d))
    print(gpu.uploads())
    print(gpu.downloads())
}
pipeline(ones(2,3),[2,3,4])
pipeline(zeros(0,3),[5])
a=[1,2,3]
GPU { x=a+1 }
work=5*3
GPU { x=x+2 }
print(work)
print(sum(x))
print(gpu.downloads())
GPU { x=x+1 }
observed=sum(x)
GPU { y=x*2 }
print(observed)
print(sum(y))
print(gpu.downloads())
GPU { x=a*2 }
factor=7
GPU { y=x+factor }
print(sum(y))
print(gpu.downloads())
GPU { x=a+1 }
x[1]=10
GPU { y=x+1 }
print(sum(y))
print(gpu.downloads())
'@ | Set-Content interleaved.zw -Encoding ascii
    foreach ($mode in 'release','no-opt') {
        & $compiler build interleaved.zw "--$mode" -o interleaved.exe
        if ($LASTEXITCODE) { throw "Interleaved build failed $mode" }
        $rows=& .\interleaved.exe
        if ($LASTEXITCODE -or ($rows -join ',') -ne '1,0,2,32,12,24,36,1,1,3,1,3,20,0,0,0,1,1,15,15,2,18,36,4,33,6,19,8') {
            throw "Interleaved mismatch $mode $rows"
        }
    }
    'a=ones(2,3) b=ones(3,2) GPU { x=a+1; y=x+b }' | Set-Content mismatch.zw -Encoding ascii
    $rows=& $compiler mismatch.zw
    if ($LASTEXITCODE -ne 1 -or $rows -notcontains 'Invalid array') { throw "Missing chain shape check $rows" }
    foreach ($bad in 'GPU async { b=a*2 } print(b[0])','GPU async { b=a+2 } b=ones(1)','GPU async { a[0]=3 }') {
        "a=[2] $bad" | Set-Content invalid.zw -Encoding ascii
        $message=& $compiler build invalid.zw
        if (!$LASTEXITCODE -or (Test-Path invalid.exe)) { throw "Accepted invalid async use $bad" }
    }
    Write-Output 'GPU cache, placement, async, resident arrays and interleaved CPU checks passed'
} finally { Pop-Location }
