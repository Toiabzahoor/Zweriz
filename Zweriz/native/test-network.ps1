param([string]$Executable=(Get-Command zweriz.exe -ErrorAction Stop).Source)
$ErrorActionPreference='Stop'
$tool=(Resolve-Path -LiteralPath $Executable).Path
$root=Split-Path -Parent $PSScriptRoot
$dir=New-Item -ItemType Directory -Path "$root/target/windows/network-$([guid]::NewGuid())"
function Start-NetworkCase($name,$source) {
    $source | Set-Content "$dir/$name.zw" -Encoding utf8
    & $tool build "$dir/$name.zw" -o "$dir/$name.exe"
    if ($LASTEXITCODE) { throw "Build failed $name" }
    Start-Process -FilePath "$dir/$name.exe" -WindowStyle Hidden -RedirectStandardOutput "$dir/$name.txt" -PassThru
}
function Confirm-NetworkCase($process,$name) {
    if (!$process.WaitForExit(10000)) { $process.Kill(); throw "Timeout $name" }
    $process.WaitForExit()
    $text=[IO.File]::ReadAllText("$dir/$name.txt").Trim()
    if ($process.ExitCode -or $text -ne 'passed') { throw "Failure $name ($($process.ExitCode)) $text" }
}
$server=[Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,0)
$server.Start()
$port=$server.LocalEndpoint.Port
try {
    $client=Start-NetworkCase client @"
url="http://127.0.0.1:$port"
assert(net.http_get(url+"/hello?q=1")=="世界")
assert(net.ok() and net.status()==200)
assert(net.http_post(url+"/save","a=123")=="saved")
assert(net.status()==201)
assert(net.http_get(url+"/missing")=="missing")
assert(net.ok() and net.status()==404)
assert(net.http_get(url+"/large")=="")
assert(not net.ok())
assert(net.tcp_send("127.0.0.1:$port","Zweriz 東京"))
assert(net.http_get("file:///no")=="")
assert(not net.ok() and net.status()==0)
print("passed")
"@
    foreach ($case in 'hello','save','missing','large','tcp') {
        $pending=$server.AcceptTcpClientAsync()
        if (!$pending.Wait(6000)) { throw "No request $case $(Get-Content "$dir/client.txt")" }
        $peer=$pending.Result
        try {
            $peer.ReceiveTimeout=5000
            $stream=$peer.GetStream()
            $reader=[IO.StreamReader]::new($stream,[Text.Encoding]::UTF8)
            if ($case -eq 'tcp') {
                if ($reader.ReadToEnd() -cne 'Zweriz 東京') { throw 'Bad TCP payload' }
                continue
            }
            $line=$reader.ReadLine()
            while ($reader.ReadLine()) {}
            $status='200 OK'
            switch ($case) {
                hello { if ($line -notlike 'GET /hello?q=1 HTTP/*') { throw $line }; $body='世界' }
                save {
                    $payload=[char[]]::new(5)
                    if ($line -notlike 'POST /save HTTP/*' -or $reader.ReadBlock($payload,0,5) -ne 5 -or ($payload -join '') -cne 'a=123') { throw "Bad POST $line" }
                    $status='201 Created'
                    $body='saved'
                }
                missing { $status='404 Not Found'; $body='missing' }
                large { $body='z'*4096 }
            }
            $bytes=[Text.Encoding]::UTF8.GetBytes($body)
            $head=[Text.Encoding]::ASCII.GetBytes("HTTP/1.1 $status`r`nConnection: close`r`nContent-Length: $($bytes.Length)`r`n`r`n")
            $stream.Write($head)
            $stream.Write($bytes)
        } finally { $peer.Dispose() }
    }
    Confirm-NetworkCase $client client
} finally {
    $server.Stop()
    if ($client -and !$client.HasExited) { $client.Kill() }
}
$listener=Start-NetworkCase listener @"
assert(net.tcp_listen("127.0.0.1:$port")=="first second")
assert(net.ok())
print("passed")
"@
try {
    for ($i=0;$i -lt 50;$i++) {
        $sender=[Net.Sockets.TcpClient]::new()
        try { $sender.Connect('127.0.0.1',$port); break }
        catch { $sender.Dispose(); Start-Sleep -Milliseconds 50 }
    }
    if (!$sender.Connected) { throw "Listener failed $(Get-Content "$dir/listener.txt")" }
    $sender.GetStream().Write([Text.Encoding]::UTF8.GetBytes('first '))
    $sender.GetStream().Write([Text.Encoding]::UTF8.GetBytes('second'))
    $sender.Dispose()
    Confirm-NetworkCase $listener listener
} finally {
    if ($sender) { $sender.Dispose() }
    if (!$listener.HasExited) { $listener.Kill() }
}
Write-Output 'HTTP GET, POST, status codes, size limits and bidirectional TCP loopback passed'
