#!/bin/bash
# Stomp run 2: only the rhythm changes (0.6, 0.5, 0.45 s), push stays 5 mm.
exec "$(dirname "$0")/stomp_go.sh" 'stomp_t=0.6+0.5+0.45,stomp_push=5' 'stomp run 2: rhythm 0.6, 0.5, 0.45 s at push 5 mm'
