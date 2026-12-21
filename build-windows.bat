@echo off
rem Build ct.exe (CLI) and ct-gui.exe (interactive GUI) on Windows.
rem Requires Rust (https://rustup.rs). No other dependencies: zero crates.
cargo build --release
echo.
echo Built: target\release\ct.exe and target\release\ct-gui.exe
echo Run ct-gui.exe for the interactive lab, or ct.exe validate / ct.exe list
pause
