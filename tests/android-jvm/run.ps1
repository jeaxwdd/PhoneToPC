# Compile and run the plain-JVM checks for the Android client's pure logic:
#   FrameIndexMaps (rotation/scale), UdpClient wire format, PreviewGeometry.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\android-jvm\run.ps1
$ErrorActionPreference = "Stop"

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$stream = Join-Path $here "..\..\android\app\src\main\java\com\phonetopc\stream"

$kotlinc = "C:\Program Files\Android\Android Studio\plugins\Kotlin\kotlinc\bin\kotlinc.bat"
if (-not (Test-Path $kotlinc)) { throw "kotlinc not found at $kotlinc" }

$androidJar = Get-ChildItem "$env:LOCALAPPDATA\Android\Sdk\platforms" -Recurse -Filter android.jar |
    Sort-Object FullName | Select-Object -Last 1
if (-not $androidJar) { throw "android.jar not found; install an SDK platform" }

$jar = Join-Path $here "jvmchecks.jar"
Push-Location $here
try {
    & $kotlinc -nowarn `
        (Join-Path $stream "FrameIndexMaps.kt") `
        (Join-Path $stream "PreviewGeometry.kt") `
        (Join-Path $stream "UdpClient.kt") `
        (Join-Path $stream "PersonInfo.kt") `
        (Join-Path $stream "BoxFollower.kt") `
        (Join-Path $stream "SecureSession.kt") `
        (Join-Path $stream "VehicleRange.kt") `
        (Join-Path $stream "SignBook.kt") `
        (Join-Path $here "JvmChecks.kt") `
        -cp $androidJar.FullName -include-runtime -d $jar
    if ($LASTEXITCODE -ne 0) { throw "kotlinc failed" }

    $java = if ($env:JAVA_HOME) { Join-Path $env:JAVA_HOME "bin\java.exe" } else { "java" }
    & $java -cp "$jar;$($androidJar.FullName)" com.phonetopc.stream.JvmChecks
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
