# Interactive desktop smoke test using Windows UI Automation.
param([string]$Executable = (Get-Command zweriz.exe -ErrorAction Stop).Source)
$ErrorActionPreference='Stop'
$compiler=(Resolve-Path -LiteralPath $Executable).Path
$root=Split-Path -Parent $PSScriptRoot
$folder=[IO.Directory]::CreateDirectory("$root\target\windows\gui-$([guid]::NewGuid())").FullName
Add-Type -AssemblyName UIAutomationClient,UIAutomationTypes,WindowsBase
# Send standard control messages to this test process only. The stock
# controls expose HWNDs even without optional UI Automation patterns.
$base=[Reflection.Assembly]::Load('WindowsBase')
$send=$base.GetType('MS.Win32.UnsafeNativeMethods').GetMethods(56) |
    Where-Object { $_.Name -eq 'SendMessage' -and $_.GetParameters()[0].ParameterType -eq [IntPtr] } |
    Select-Object -First 1
function Send-TestControlMessage($control,[int]$code,[IntPtr]$data) {
    if ($control.Current.ProcessId -ne $app.Id) { throw 'Unexpected control owner' }
    $msg=[Enum]::ToObject($send.GetParameters()[1].ParameterType,$code)
    $send.Invoke($null,@([IntPtr]$control.Current.NativeWindowHandle,$msg,[IntPtr]::Zero,$data))
}
$element=[System.Windows.Automation.AutomationElement]
$scope=[System.Windows.Automation.TreeScope]::Children
function Find-ZwerizControl([string]$Name) {
    $condition=[System.Windows.Automation.PropertyCondition]::new($element::NameProperty,$Name)
    for ($i=0;$i -lt 40;$i++) {
        if ($app.HasExited) { throw "Window exited early ($($app.ExitCode))" }
        $found=$window.FindFirst($scope,$condition)
        if ($found) { return $found }
        Start-Sleep -Milliseconds 50
    }
    throw "Missing control $Name"
}
function Invoke-ZwerizButton([string]$Name) {
    $button=Find-ZwerizControl $Name
    $null=Send-TestControlMessage $button 245 0
}
& $compiler build "$root\examples\window.zw" -o "$folder\demo.exe"
if ($LASTEXITCODE) { throw 'Window example failed to compile' }
$bytes=[IO.File]::ReadAllBytes("$folder\demo.exe")
$pe=[BitConverter]::ToInt32($bytes,60)
if ([BitConverter]::ToUInt16($bytes,$pe+92) -ne 2) { throw 'Wrong PE subsystem' }
foreach ($bad in 'gui.window(42,300,180)','gui.button("OK",0)','gui.unknown()') {
    $case="$folder\bad-$([guid]::NewGuid())"
    $bad | Set-Content "$case.zw" -Encoding ascii
    $diagnostic=& $compiler build "$case.zw"
    if (!$LASTEXITCODE -or (Test-Path "$case.exe")) { throw "Invalid GUI call accepted $bad" }
}
foreach ($test in 'form','system-close') {
    $app=Start-Process -FilePath "$folder\demo.exe" -WindowStyle Normal -PassThru
    try {
        for ($i=0;$i -lt 100;$i++) {
            $app.Refresh()
            if ($app.HasExited) { throw "Startup failed ($($app.ExitCode))" }
            if ($app.MainWindowHandle -ne 0) { break }
            Start-Sleep -Milliseconds 50
        }
        if (!$app.MainWindowHandle) { throw 'No visible main window' }
        $window=$element::FromHandle($app.MainWindowHandle)
        if ($window.Current.ClassName -ne 'ZwerizWindow') { throw 'Wrong main window class' }
        $null=Find-ZwerizControl 'Hello, Windows'
        if ($test -eq 'system-close') {
            if (!$app.CloseMainWindow() -or !$app.WaitForExit(4000) -or $app.ExitCode) { throw 'System close failed' }
            Write-Output 'System close and quit event passed'
            continue
        }
        $condition=[System.Windows.Automation.PropertyCondition]::new($element::ClassNameProperty,'Edit')
        $inputBox=$window.FindFirst($scope,$condition)
        if (!$inputBox) {
            $window.FindAll($scope,[System.Windows.Automation.Condition]::TrueCondition) | ForEach-Object {
                $_.Current | Select-Object ClassName,Name,BoundingRectangle
            } | Format-Table | Out-String | Write-Output
            throw 'Missing edit control'
        }
        $text=[Runtime.InteropServices.Marshal]::StringToHGlobalUni('Zoë 東京')
        try { $null=Send-TestControlMessage $inputBox 12 $text }
        finally { [Runtime.InteropServices.Marshal]::FreeHGlobal($text) }
        Invoke-ZwerizButton 'Say hello'
        $null=Find-ZwerizControl 'Hello, Zoë 東京!'
        Invoke-ZwerizButton 'Reset'
        $null=Find-ZwerizControl 'Ready when you are.'
        if ((Send-TestControlMessage $inputBox 14 0) -ne [IntPtr]::Zero) { throw 'Input did not clear' }
        Invoke-ZwerizButton 'Close'
        if (!$app.WaitForExit(4000) -or $app.ExitCode) { throw "Close failed ($($app.ExitCode))" }
        Write-Output 'Native window, Unicode input, click events, text update, reset and close passed'
    } finally {
        if (!$app.HasExited) {
            $null=$app.CloseMainWindow()
            if (!$app.WaitForExit(2000)) { $app.Kill() }
        }
    }
}
