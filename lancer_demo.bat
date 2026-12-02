@echo off
REM Lance l'interface de demonstration du projet (Streamlit) avec Anaconda.
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat"
echo Ouverture de l'interface dans le navigateur (http://localhost:8501)...
streamlit run app_seismes.py
pause
