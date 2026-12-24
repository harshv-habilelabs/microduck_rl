#!/bin/bash
# Low slow stomp: hip motors 60 deg (8 mm lower than G), push 3 mm, 0.8 s per foot, the same try twice, stops itself at 13 deg.
exec "$(dirname "$0")/stomp_go.sh" 'stomp_t=1.6,stomp_push=3,stomp_ramp=1,stomp_crouch=8,stomp_repeat=2,stomp_guard=13' 'low slow stomp: hip 60 deg, push 3 mm, 1.6 s cycle, same try twice'
