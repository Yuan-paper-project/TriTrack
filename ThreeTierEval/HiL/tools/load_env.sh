# Shared tritrack.env loader.  Source this, do not execute it:
#
#     source "$TRITRACK_ROOT/tools/load_env.sh"
#
# Reads the KEY=VALUE pairs from tritrack.env (gitignored; tritrack.env.example
# documents every key) into the environment.  Parsed rather than sourced, so a
# value is taken literally: no word splitting, no glob expansion, and nothing in
# the file can execute.  A variable already exported wins, which is what lets a
# wrapper like baselines/run_simlingo.sh override one key before delegating.
#
# Mirrors tritrack/config.py:_load_env_file — keep the two in step.

_tritrack_load_env() {
    local env_file="${1:?load_env.sh: env file path required}"
    local line key val
    [[ -f "$env_file" ]] || return 0
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line#"${line%%[![:space:]]*}"}"          # strip leading blanks
        [[ -z "$line" || "$line" == \#* || "$line" != *=* ]] && continue
        key="${line%%=*}"; val="${line#*=}"
        key="${key//[[:space:]]/}"
        val="${val#"${val%%[![:space:]]*}"}"             # trim value both ends
        val="${val%"${val##*[![:space:]]}"}"
        [[ -z "${!key+set}" ]] && export "$key=$val"
    done < "$env_file"
    # Explicit: a while loop returns the status of the last command its body
    # ran, and that is the `[[ -z ... ]]` guard above, which is FALSE (1) when
    # the file's last KEY was already exported. Callers run under `set -e`, so
    # returning that 1 aborted them silently with no output — and it fired
    # exactly in the wrapper case this function exists to support
    # (baselines/run_simlingo.sh exports SIMLINGO_PYTHON, then delegates).
    return 0
}
