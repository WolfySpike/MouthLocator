@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" goto :install

echo 正在创建项目专用的 Python 3.11 环境...
py -3.11 -m venv .venv
if errorlevel 1 goto :failed

:install
echo 正在安装依赖...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -X utf8 download_model.py
if errorlevel 1 goto :failed
echo 准备完成。双击“启动程序.bat”即可打开程序。
popd
pause
exit /b 0

:failed
echo 安装未完成。请查看上方的错误信息和 README.md 中的常见问题。
popd
pause
exit /b 1
