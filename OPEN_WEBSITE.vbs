' GLUCO-PILOT AI: opens the website. Starts the server invisibly if it isn't running yet.
' Double-click this file (or the desktop icon "GLUCO-PILOT AI").
' Called with the argument "nobrowser" at Windows start-up: only starts the server.
Option Explicit
Dim sh, dir, http, running, i, openBrowser
Set sh = CreateObject("WScript.Shell")
dir = "D:\ml project\diabetes"
openBrowser = True
If WScript.Arguments.Count > 0 Then
  If LCase(WScript.Arguments(0)) = "nobrowser" Then openBrowser = False
End If

Function IsUp()
  On Error Resume Next
  Dim req
  Set req = CreateObject("MSXML2.XMLHTTP")
  req.Open "GET", "http://127.0.0.1:8050/", False
  req.Send
  IsUp = (Err.Number = 0 And req.Status = 200)
  On Error GoTo 0
End Function

If Not IsUp() Then
  sh.CurrentDirectory = dir
  ' window style 0 = hidden; False = don't wait
  sh.Run "cmd /c """"" & dir & "\engine\.venv\Scripts\python.exe"" dashboard\server.py > dashboard\server.log 2>&1""", 0, False
  For i = 1 To 60                 ' wait up to ~60 s for the server to answer
    WScript.Sleep 1000
    If IsUp() Then Exit For
  Next
End If

If openBrowser Then sh.Run "http://127.0.0.1:8050/"
