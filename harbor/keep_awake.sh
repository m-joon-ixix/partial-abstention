# Sourced by the Harbor launchers: hold a Windows "system required" request while a run lasts.
#
# Under WSL, Windows does not count work inside WSL as activity, so the laptop sleeps mid-run
# (2026-11-11: ~3.3 of 4.9 h lost). keep_awake_start starts a hidden powershell.exe that calls
# SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) and then blocks reading its stdin,
# which is a pipe held open by this shell. When the launcher exits -- normally, on error, or
# killed -- the pipe closes, PowerShell exits, and Windows' normal sleep settings apply again.
# The display may still turn off; only system sleep is blocked. On macOS it runs `caffeinate -i -w <pid>`,
# which holds idle sleep off until this shell exits. On other hosts it does nothing.

keep_awake_start() {
  if [[ "$(uname -s)" == Darwin ]] && command -v caffeinate >/dev/null 2>&1; then
    caffeinate -i -w $$ &
    PART_ABS_CAFFEINATE_PID=$!
    echo "keep-awake: macOS idle sleep blocked for this run (caffeinate; a closed lid on battery still sleeps)."
    return 0
  fi
  if ! command -v powershell.exe >/dev/null 2>&1; then
    echo "keep-awake: not under WSL or macOS; the host's own sleep settings apply."
    return 0
  fi
  # Passed base64-encoded (UTF-16LE) so no quoting survives Windows command-line parsing.
  local script encoded
  script='$ProgressPreference = "SilentlyContinue"
$sig = '"'"'[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'"'"'
Add-Type -Namespace PartAbs -Name Power -MemberDefinition $sig
if ([PartAbs.Power]::SetThreadExecutionState([uint32]2147483649) -eq 0) { exit 1 }
[Console]::Out.WriteLine("keep-awake: Windows system sleep blocked for this run.")
while ($null -ne [Console]::In.ReadLine()) { }
[void][PartAbs.Power]::SetThreadExecutionState([uint32]2147483648)'
  encoded="$(printf '%s' "$script" | iconv -t UTF-16LE | base64 -w0)"
  exec {PART_ABS_AWAKE_FD}> >(powershell.exe -NoProfile -NonInteractive -WindowStyle Hidden -EncodedCommand "$encoded" 2>/dev/null | tr -d '\r')
  PART_ABS_AWAKE_ACTIVE=1
}

keep_awake_stop() {
  if [[ -n "${PART_ABS_CAFFEINATE_PID:-}" ]]; then
    kill "$PART_ABS_CAFFEINATE_PID" 2>/dev/null
    PART_ABS_CAFFEINATE_PID=
    echo "keep-awake: released; normal macOS sleep settings apply again."
  fi
  if [[ -n "${PART_ABS_AWAKE_ACTIVE:-}" ]]; then
    exec {PART_ABS_AWAKE_FD}>&-
    PART_ABS_AWAKE_ACTIVE=
    echo "keep-awake: released; normal Windows sleep settings apply again."
  fi
}
