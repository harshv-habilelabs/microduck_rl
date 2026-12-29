# Sourced by the launchers, not run: reads deploy/robot.local.env (see robot.local.env.example).
# Gives K (ssh options: key, known host only), LOGIN (user), ROBOT_HOST, ROBOT_IP. ROBOT_IP=... in front of a command still wins.
_env="${ROBOT_ENV:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/robot.local.env}"; _ip="${ROBOT_IP:-}"
if [ ! -f "$_env" ]; then echo "No connection details: copy deploy/robot.local.env.example to deploy/robot.local.env and fill it in." >&2; return 2; fi
. "$_env"
[ -z "$_ip" ] || ROBOT_IP="$_ip"
LOGIN="$ROBOT_USER"; K=(-o "HostKeyAlias=$ROBOT_HOST" -o StrictHostKeyChecking=yes -i "$ROBOT_KEY")
