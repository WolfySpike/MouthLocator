@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" goto :missing
if not exist "models\face_landmarker.task" goto :missing
".venv\Scripts\python.exe" -X utf8 -m unittest discover -s tests -p "test_*.py" -v
set "result=%errorlevel%"
popd
pause
exit /b %result%

:missing
echo 请先双击 setup.bat 安装依赖并准备模型。
popd
pause
exit /b 1
