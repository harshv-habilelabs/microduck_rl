#!/bin/bash
# duck.sh          : the duck stands up once and stays standing; a short menu starts the runs; 0 = off (it folds by itself).
# duck.sh sitting  : the same with the list of 12 tries.      duck.sh fold : only the friend's fold.      duck.sh walks : kinds of walk, one key each.
HERE="$(cd "$(dirname "$0")" && pwd)"
case "$1" in
  ''|sitting|walks) exec python3 -u "$HERE/duck_session.py" "$@";;
  fold) "$HERE/friend_call.sh" fold;;
  *) echo "(There is one menu now: $1 is in it too.)"; exec python3 -u "$HERE/duck_session.py";;
esac
