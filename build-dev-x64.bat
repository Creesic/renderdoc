@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
pushd "%SCRIPT_DIR%" >nul 2>&1
if errorlevel 1 (
  echo Failed to enter script directory: "%SCRIPT_DIR%"
  exit /b 1
)

set "REPO_ROOT=%CD%"
set "SOLUTION=%REPO_ROOT%\renderdoc.sln"
if not exist "%SOLUTION%" (
  echo Missing solution file: "%SOLUTION%"
  popd >nul
  exit /b 1
)

if not defined RENDERDOC_CONFIGURATION set "RENDERDOC_CONFIGURATION=Development"
if not defined RENDERDOC_PLATFORM set "RENDERDOC_PLATFORM=x64"
if not defined RENDERDOC_PLATFORM_TOOLSET set "RENDERDOC_PLATFORM_TOOLSET=v145"

set "MSBUILD="
if defined RENDERDOC_MSBUILD if exist "%RENDERDOC_MSBUILD%" set "MSBUILD=%RENDERDOC_MSBUILD%"

if not defined MSBUILD (
  set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
  if exist "%VSWHERE%" (
    for /f "usebackq delims=" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.Component.MSBuild -find MSBuild\**\Bin\MSBuild.exe`) do (
      if not defined MSBUILD set "MSBUILD=%%I"
    )
  )
)

if not defined MSBUILD if exist "C:\Program Files\Microsoft Visual Studio\18\Community\MSBuild\Current\Bin\MSBuild.exe" set "MSBUILD=C:\Program Files\Microsoft Visual Studio\18\Community\MSBuild\Current\Bin\MSBuild.exe"

if not defined MSBUILD (
  echo Could not locate MSBuild.exe.
  echo Set RENDERDOC_MSBUILD to an explicit path if Visual Studio is installed in a non-standard location.
  popd >nul
  exit /b 1
)

echo Building "%SOLUTION%"
echo   Configuration: %RENDERDOC_CONFIGURATION%
echo   Platform:      %RENDERDOC_PLATFORM%
echo   Toolset:       %RENDERDOC_PLATFORM_TOOLSET%
echo   MSBuild:       %MSBUILD%

"%MSBUILD%" "%SOLUTION%" /t:Rebuild /m /nologo /verbosity:minimal /p:Configuration=%RENDERDOC_CONFIGURATION%;Platform=%RENDERDOC_PLATFORM%;PlatformToolset=%RENDERDOC_PLATFORM_TOOLSET%
if errorlevel 1 (
  set "BUILD_EXIT=!ERRORLEVEL!"
  echo Build failed with exit code !BUILD_EXIT!.
  popd >nul
  exit /b !BUILD_EXIT!
)

set "OUTPUT_DIR=%REPO_ROOT%\%RENDERDOC_PLATFORM%\%RENDERDOC_CONFIGURATION%"
set "QRENDERDOC_EXE=%OUTPUT_DIR%\qrenderdoc.exe"
set "RENDERDOC_DLL=%OUTPUT_DIR%\renderdoc.dll"
set "RENDERDOCCMD_EXE=%OUTPUT_DIR%\renderdoccmd.exe"

if not exist "%QRENDERDOC_EXE%" (
  echo Build finished but missing "%QRENDERDOC_EXE%"
  popd >nul
  exit /b 1
)

if not exist "%RENDERDOC_DLL%" (
  echo Build finished but missing "%RENDERDOC_DLL%"
  popd >nul
  exit /b 1
)

if not exist "%RENDERDOCCMD_EXE%" (
  echo Build finished but missing "%RENDERDOCCMD_EXE%"
  popd >nul
  exit /b 1
)

echo Build succeeded.
echo   %QRENDERDOC_EXE%
echo   %RENDERDOC_DLL%
echo   %RENDERDOCCMD_EXE%

popd >nul
exit /b 0
