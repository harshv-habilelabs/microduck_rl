#!/bin/bash
# Steady waddle at pose G: full left-right cycle 0.75 s three times the same, then 1.5 s once. Push 4 mm.
exec "$(dirname "$0")/stomp_go.sh" 'stomp_t=0.75+0.75+0.75+1.5,stomp_push=4' 'waddle: 0.75 s cycle x3 same, then 1.5 s, push 4 mm, pose G'
