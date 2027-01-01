param([ValidateSet('86','89','120','all')] [string]$Arch='86')
$ErrorActionPreference='Stop'
function Invoke-Checked([string]$Tool,[string[]]$Params) {
  & $Tool @Params
  if ($LASTEXITCODE -ne 0) { throw "$Tool failed with $LASTEXITCODE" }
}
Set-Location $PSScriptRoot
$vs = & 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe' -latest -version '[17.0,18.0)' -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
Invoke-Checked cl.exe @('/nologo','/std:c++17','/EHsc','stream-test.cpp','/Fe:stream-test.exe')
Invoke-Checked "$PSScriptRoot/stream-test.exe" @()
$sdk=Join-Path $env:RUNNER_TEMP 'loxi-sdk'
New-Item -Type Directory -Path $sdk,output | Out-Null
foreach ($pkg in (Get-Content sdk.json -Raw | ConvertFrom-Json)) {
  $zip=Join-Path $sdk 'package.zip'
  Invoke-Checked curl.exe @('-fLsS','--retry','3',$pkg.url,'-o',$zip)
  if ((Get-FileHash $zip).Hash -ne $pkg.sha256) { throw "Bad hash for $($pkg.url)" }
  $src=Join-Path $sdk ([IO.Path]::GetFileNameWithoutExtension($pkg.url))
  Invoke-Checked 7z @('x',$zip,"-o$sdk",'-y','-bso0')
  Copy-Item "$src\*" $sdk -Recurse -Force
  Remove-Item -LiteralPath $zip
}
$env:CUDA_PATH=$sdk
$env:Path="$sdk\bin;$env:Path"
Invoke-Checked nvcc @('--version')
$targets=if ($Arch -eq 'all') {'86','89','120'} else {$Arch}
foreach ($target in $targets) {
  Invoke-Checked node @('prepare.mjs','upstream',$target)
  $dir="build-$target"
  Invoke-Checked cmake @('-S','upstream/engines/nvidia/loxi-edit/native','-B',$dir,'-G','Ninja','-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CUDA_FLAGS=-Xcompiler=/Zc:__cplusplus -D_USE_MATH_DEFINES',"-DCMAKE_CUDA_ARCHITECTURES=$target","-DCUDAToolkit_ROOT=$sdk","-DLOCAVATAR_CUDNN_ROOT=$sdk")
  Invoke-Checked cmake @('--build',$dir,'--target','loxi_native','--parallel','2')
  $out="output/sm$target"
  New-Item -Type Directory $out | Out-Null
  Copy-Item "$dir/bin/loxi_native.exe",upstream/LICENSE,upstream/NOTICE,upstream/THIRD_PARTY_NOTICES.md,README.md $out
  Copy-Item upstream/licenses $out -Recurse
  (Get-FileHash "$out/loxi_native.exe").Hash+'  loxi_native.exe' | Set-Content "$out/SHA256SUMS.txt" -Encoding ascii
}
