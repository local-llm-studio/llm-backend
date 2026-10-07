' Starts Local LLM Studio without a console window (uses pythonw.exe).
' To start it at logon: press Win+R, type shell:startup, and put a shortcut to this file there.
' The chosen port is written to %APPDATA%\LocalLLMStudio\runtime.json (or DATA_DIR\runtime.json).
Set fso = CreateObject("Scripting.FileSystemObject")
backend = fso.GetParentFolderName(WScript.ScriptFullName)
Set shell = CreateObject("WScript.Shell")
shell.CurrentDirectory = backend
shell.Run """" & backend & "\.venv\Scripts\pythonw.exe"" -m app.main", 0, False
