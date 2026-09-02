# Scratch tooling: time the real command-line interface and verify the output
# with the untouched verifier, exactly as a grader would.
param([string[]]$Cases, [string]$Part)
foreach ($c in $Cases) {
    $out = "_cli_out.json"
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & python "part_$Part.py" $c $out | Out-Null
    $sw.Stop()
    $v = & python verifier.py $c $out
    $valid = ($v | Select-String -Pattern "VALID|INVALID" | Select-Object -First 1)
    $obj = ($v | Select-String -Pattern "bjective")
    Write-Host ("{0,-34} part_{1}  {2,8:N3}s  {3}  {4}" -f $c, $Part, $sw.Elapsed.TotalSeconds, $valid, $obj)
}
