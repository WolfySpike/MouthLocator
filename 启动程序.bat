@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" goto :missing
if not exist "models\face_landmarker.task" goto :missing
echo 正在加载嘴巴定位程序，请稍候...
".venv\Scripts\python.exe" -E -s -B -X utf8 -X faulthandler app.py > "startup.log" 2>&1
if not "%errorlevel%"=="0" goto :failed
popd
exit /b 0

:missing
echo 请先双击 setup.bat 安装依赖并准备模型，或按 README.md 中的命令运行。
popd
pause
exit /b 1

:failed
type "startup.log"
echo 启动失败。可查看当前目录中的 startup.log 排查原因。
popd
pause
exit /b 1
